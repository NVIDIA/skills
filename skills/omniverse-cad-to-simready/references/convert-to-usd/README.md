# Convert to USD

## When to Use

Use this reference as the conversion router. Ask the converter references which source they support, choose the highest-priority supported reference, preserve conversion metadata, and hand off the result to minimum USD validation before deeper `omni-asset-validate`, `omni-asset-validate-geometry`, `omni-asset-validate-physics`, and `simready-validate` checks.

Do not perform detailed format-specific conversion here when a specialized converter reference exists.

For NVIDIA-backed conversion references, preserve the upstream tool names. The router does not maintain a mesh/CAD/Gaussian-splat extension table; it calls each reference's probe mode and lets that reference read its upstream capability source.

## Prerequisites

- Python 3.12 and `uv` (per repo `README.md`).
- Prefer a ready `PHYSICAL_AI_PREFLIGHT_MANIFEST` from the `preflight`
  reference. NVIDIA-backed converter references consume prepared upstream roots
  and executables from that manifest before falling back to direct legacy
  discovery. When `PHYSICAL_AI_REQUIRE_PREFLIGHT=1` is set, missing converter
  readiness blocks at the preflight guardrail.
- For `.ply` input, preflight and the converter probes use the same Gaussian
  splat header signature. Use `--source-format gsplat` during preflight when a
  nonstandard splat PLY lacks the complete signature.
- The selected converter backend must be installed and reachable before
  conversion runs.
- CAD routes use the self-contained `usd-convert-cad>=0.4.0,<0.5` wheel in
  an isolated Python 3.12 environment, exposed through `USD_CONVERT_CAD_PYTHON`
  or the preflight manifest. The wheel bundles OpenUSD and the CAD runtime;
  no separate Kit installation or extension-registry download is required.
- Per the [wheel README](https://github.com/NVIDIA-Omniverse/usd-convert-cad/blob/v0.4.0/README.md),
  package-index access is needed during installation only. Supported platforms
  are Windows x86_64, Linux x86_64 and Linux aarch64; proprietary CAD formats
  can require CAD Converter licensing. On native Windows Arm64 (including N1X),
  use a Windows x86-64 or Linux x86-64 host for CAD conversion. A separate
  x64 Python environment under emulation uses the x64 wheel. Do not install
  that wheel into a native Arm64 environment. On Linux aarch64, `.dwg`, `.dxf`,
  `.rvt` and `.rfa` are unsupported.

## Routing

Do not classify NVIDIA-backed inputs from a router-owned extension table. Existing USD files are detected locally, then the router queries converter references in priority order:

| Probe source | Route |
|---|---|
| URDF reference probe | `urdf-usd-converter` |
| MuJoCo reference probe, including XML `<mujoco>` root inspection | `mujoco-usd-converter` |
| Upstream `usd-convert-gsplat` CLI source inspected by the `usd-convert-gsplat` reference | `usd-convert-gsplat` |
| Upstream `usd-convert-asset` v1.1 skill format table inspected by the `usd-convert-asset` reference | `usd-convert-asset` for FBX, OBJ, glTF, GLB, STL, and ordinary PLY |
| Upstream `usd-convert-cad` SKILL.md Supported Formats table inspected by the `usd-convert-cad` reference probe | `usd-convert-cad`; NVIDIA-backed source conversion delegates to upstream `usd-convert-cad` |
| Existing OpenUSD layer or package signature | Skip conversion and route to `validate-usd-minimum` |

If more than one converter reference reports support, the router selects by converter-reference priority and records a warning. If no reference reports support, return an unsupported report rather than guessing.

The router owns final converter selection. Preflight only prepares the
dependencies selected from the source suffix, the PLY header signature, or an
explicit source format. A preflight selection does not replace converter probes.

For ambiguous mesh-like suffixes such as STL, rely on upstream converter capability from each converter reference probe instead of hard-coding a local route in the router.

## USD Exchange Backing

Most conversion routes eventually hand off to a usdex consumer:

| Conversion path | Underlying consumer |
|---|---|
| `urdf-usd-converter` | `urdf_usd_converter`, direct `usdex.core` |
| `mujoco-usd-converter` | `mujoco_usd_converter`, direct `usdex.core` |
| `usd-convert-cad` routes | Self-contained wheel pinned by `upstream-versions.lock.json`, with its bundled OpenUSD and CAD conversion runtime |

`usd-convert-asset>=2.0.0,<2.1` is installed from public PyPI in an isolated Python
3.12 (3.12.4 or later) environment and invoked as a subprocess to avoid bundled OpenUSD conflicts.
Gaussian-splat PLY remains routed through `usd-convert-gsplat`. Downstream validation still follows the OpenUSD Exchange
SDK 2.3 stage and metadata contract where applicable; use the OpenUSD Exchange
SDK / usdex reference for repo authoring rules and `omni-asset-validate` for
the workflow validation wrapper.

## Instructions

1. Locate the source asset and relevant sidecar files.
2. Check whether the input is already OpenUSD.
   Distinguish a prior conversion output identified by a matching successful
   adjacent `conversion.json` from a new input. Select the USD file explicitly
   before reusing that output.
3. Identify required asset roots such as mesh folders, texture folders, ROS package roots, or MJCF asset directories.
4. Run each converter reference probe and select the first supported reference in router priority order.
5. Confirm the installed reference script and selected converter dependency are available before running conversion.
   Read the selected reference's workflow guidance and upstream instructions
   to choose converter options before calling the router; it selects and runs
   the converter in one call.
6. For CAD inputs, let the `usd-convert-cad` reference verify the
   `usd-convert-cad` wheel is importable in the resolved interpreter before it
   invokes conversion. Do not import the wheel or start a converter runtime
   directly from this router.
7. Convert to a dedicated output directory with `convert-to-usd`, not next to source files unless the user requested that location.
8. Record a conversion report with source, converter, output, warnings, and next validation step.
9. Hand off the generated USD artifact to `validate-usd-minimum`.

## CLI Pattern

Additional options after the source and output paths are forwarded unchanged
to the selected converter reference, not to capability probes. That reference
handles its wrapper options and delegates converter-specific options to the
upstream CLI where supported. The router does not choose material settings or
translate flags between converters. Existing USD skips conversion and reports
a warning if converter options were supplied.

Prefer the installed reference-local script instead of assembling ad hoc commands:

```bash
python3 scripts/run.py /path/to/source_asset /path/to/output_dir --report /path/to/conversion_report.json
```

When running from outside the skill directory, use the installed skill path:

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/convert-to-usd/scripts/run.py /path/to/source_asset /path/to/output_dir --report /path/to/conversion_report.json
```

Check router dependencies with:

```bash
python3 scripts/check_dependencies.py --report dependency-check.json
```

### Source Units

STL, OBJ, and ordinary PLY coordinates carry no length unit, so the selected
converter assumes one. When the real unit is known from the asset context,
pass it to the router; it is consumed by the router, not forwarded:

```bash
python3 scripts/run.py mug.stl output_dir --report conversion_report.json --source-units m
```

After a successful conversion, the router re-declares `metersPerUnit` on the
converted layers to the given unit (`m`, `dm`, `cm`, `mm`, `um`, `in`, `ft`)
and records the before/after unit and bounds under `source_units`.
Coordinates are not changed. Formats that carry their own units, and existing
USD, are rejected. `validate-usd-minimum` warns when the resulting physical
size is implausible.

When the unit is unknown, ask which units fit the identified object's expected
size (from `identify-asset-context`). This changes nothing; `suggested_unit` is
set only when exactly one unit fits:

```bash
python3 scripts/declare_source_units.py output_dir/mug.usd --suggest-for-size 0.07 0.15 --report units_suggestion.json
```

These formats carry no up axis either. `--source-up-axis {Y,Z}` re-declares
`upAxis` on the converted layers the same way, without moving coordinates, and
records the result under `source_up_axis`. To choose it, report which face the
geometry rests on (the largest flat area at an extreme of the bounds); this
changes nothing:

```bash
python3 scripts/declare_source_units.py output_dir/mug.usd --suggest-up-axis --report up_axis_suggestion.json
python3 scripts/run.py mug.stl output_dir --report conversion_report.json --source-units m --source-up-axis Z
```

`suggested_up_axis` is set only when the resting face is -Y or -Z. Another resting
face needs a rotation, which this script does not author.

Resolve relative conversion paths from the JSON report directory, or the launch directory without a JSON report. Keep diagnostic reports private.

## Output Format

Every conversion path should produce or report:

| Field | Meaning |
|---|---|
| `source_asset_path` | Original input file or directory. |
| `source_format` | Detected format, such as `urdf`, `mjcf`, `gsplat`, `cad`, or `usd`. |
| `converter_reference` | Reference selected for conversion. |
| `converter_tool` | Library, CLI, or application used by the converter reference. |
| `output_directory` | Directory containing the generated USD artifact and sidecar output. |
| `output_usd_path` | Primary USD layer or package generated by conversion. |
| `sidecar_inputs` | Meshes, textures, package roots, or extra files needed to convert. |
| `warnings` | Non-fatal issues, assumptions, and missing optional information. |
| `errors` | Blocking failures or unsupported features. |
| `source_units` | Present when `--source-units` was given (declared unit, `metersPerUnit` before/after, updated layers, and bounds in metres) or with `declared: false` for unitless sources converted without `--source-units` (recording the converter's assumed `meters_per_unit` and `up_axis`). |
| `source_up_axis` | Present when `--source-up-axis` was given: declared axis, `upAxis` before/after, and updated layers. |
| `next_step` | Usually `validate-usd-minimum`. |

Markdown is acceptable for the first report. JSON can be added later when schemas exist.

## Scripts

| Script | Purpose | Usage |
|--------|---------|-------|
| `scripts/run.py` | Query converter reference probes, route to the selected reference, and produce a normalized conversion report. | Execute: `python3 scripts/run.py <source_asset> <output_dir> --report <conversion_report.json>`. Calls external converters via subprocess (network on first CAD run). |
| `scripts/check_dependencies.py` | Verify the converter dependencies referenced by `run.py` are reachable. | Execute: `python3 scripts/check_dependencies.py --report <dependency_report.json>`. Read-only; no network. |
| `scripts/declare_source_units.py` | Re-declare `metersPerUnit` of a converted unitless source (STL, OBJ, PLY) to its real unit; `run.py --source-units` calls it. Also `--source-up-axis` for the up axis. With `--suggest-for-size MIN MAX` or `--suggest-up-axis` it only reports the unit or up axis that fits. | Execute: `python3 scripts/declare_source_units.py <converted.usd> --source-units m --report <units_report.json>`. Requires OpenUSD Python; edits the converted layers in place except in suggest mode. |
| `scripts/report_schema.json` | JSON Schema for the conversion report shape. | Reference: read for expected report structure. |

## Limitations

- This router does not perform detailed format-specific conversion when a
  specialized converter reference exists.
- This router does not own NVIDIA-backed source-extension tables. Update the
  upstream converter reference or upstream repo when format capability changes.
- FBX, OBJ, glTF/GLB, STL, and ordinary PLY inputs supported by
  `usd-convert-asset` use that reference; CAD-native inputs continue through
  `usd-convert-cad`.
- Ambiguous source types are only routed when a converter reference probe
  reports support.

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| NVIDIA-backed conversion is blocked | The `usd-convert-cad` wheel is not installed/importable, the resolved interpreter is not Python 3.12, `USD_CONVERT_CAD_PYTHON` points at the wrong interpreter, or converter licensing is unavailable | Return a `blocked` conversion report with the specific readiness or conversion dependency and the install hint. Do not switch to another converter or substitute tooling. NVIDIA-backed source conversion must delegate to the `usd-convert-cad` reference. |
| CAD conversion is blocked on import or version | The manifest-pinned `usd-convert-cad` wheel is not installed in the resolved interpreter, a different version is installed, or its bundled `pxr` conflicts with another OpenUSD in a shared interpreter | Install the version shown in `upstream-versions.lock.json` into an isolated Python 3.12 environment and point `USD_CONVERT_CAD_PYTHON` (or `--usd-convert-cad-python`) at that interpreter, then rerun. |
| A Gaussian splat PLY selects `usd-convert-asset` | The PLY header lacks one or more standard splat properties | Confirm the source is a Gaussian splat. For a nonstandard splat, rerun preflight with `--source-format gsplat`; otherwise keep the ordinary PLY asset route. |
| A source routes to an unexpected converter | More than one reference reported support, or a capability snapshot changed | Inspect the report warnings. The router records the priority-selected reference and warns when multiple probes report support. |

## Runtime Availability

Do not imply that `uv sync` installs every source converter runtime. URDF,
MuJoCo/MJCF, and the repo Python dependencies are handled by the project
environment, but NVIDIA-backed source conversion requires an installed and
validated `NVIDIA-Omniverse/usd-convert-cad` checkout. If that runtime is
missing or does not support the source, preserve the blocked conversion report
and its `install_hint` instead of attempting an unrequested local build or
substituting another converter.

## Unsupported Cases

For STL and OBJ the router checks the converted stage with OpenUSD. If it
contains no geometry, verify that the bytes match the file extension and retry
with the corrected source. Temporary output is discarded on failure. An
existing root USD stays in place until a successful conversion replaces it.
Use a fresh directory when sidecar names overlap. The recorded converter
command names the temporary destination. Use `output_usd_path` for validation.

Do not pretend a conversion succeeded if a converter is unavailable or cannot parse the source. Produce a clear blocked report that includes:

- detected format
- missing converter or dependency
- source files inspected
- expected converter reference
- recommended next action

NVIDIA-backed source conversion must delegate to the `usd-convert-cad`
reference, including the source types listed in the upstream `usd-convert-cad`
SKILL.md Supported Formats table. The `usd-convert-cad` reference probe parses
that table live from a checkout of the repo (falling back to a built-in
snapshot when offline); conversion itself runs the self-contained
`usd-convert-cad` pip wheel, which bundles its own OpenUSD and CAD conversion
runtime (no Omniverse Kit app or converter extensions).
If the wheel is not importable in the resolved Python 3.12 interpreter, or
platform support, licensing, or conversion support is unavailable, return a
blocked conversion report rather than switching to any other converter or
substitute tooling. The higher-level router must not override converter
capability with its own source-extension list.
