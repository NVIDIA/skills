# Convert CAD to USD

## When to Use

Use this reference for NVIDIA-backed source conversion. Conversion delegates to the standalone `usd-convert-cad` Python wheel, a self-contained converter that bundles its own OpenUSD (`pxr`) runtime. There is no Omniverse Kit app, no extension-registry pull, no `config.env`, and no EULA prompt.

Guardrail: `usd-convert-cad` is the only allowed converter backend for this reference's NVIDIA-backed source conversion on all supported architectures, including Linux arm64. Do not fall back to `usd-convert-asset`, hand-authored USD, mesh converters, or other substitute CAD converters.

## Upstream Reference

- NVIDIA Omniverse `usd-convert-cad` repository: `https://github.com/NVIDIA-Omniverse/usd-convert-cad`
- Upstream CAD conversion skill (authoritative Supported Formats and converter options for the tested runtime): `https://github.com/NVIDIA-Omniverse/usd-convert-cad/blob/v0.4.0/skills/omniverse-cad-to-usd/SKILL.md`

When it can, preflight clones the ref pinned in `upstream-versions.lock.json` so this SKILL.md is available locally; a missing checkout is reported as skipped, never blocked. `run.py --probe` parses that tested Supported Formats table instead of silently adopting changes from a newer upstream release. Browser, raw-file fetches, or unauthenticated GitHub access can fail depending on access level. If that happens, use an authenticated local clone of `https://github.com/NVIDIA-Omniverse/usd-convert-cad` at the pinned ref and read the referenced paths from that checkout.

The wheel bundles its own OpenUSD (`pxr`) runtime, so install it into a dedicated Python 3.12 interpreter to avoid clashing with any other `pxr` distribution in a shared environment. Point this reference at that interpreter with `--usd-convert-cad-python` or the `USD_CONVERT_CAD_PYTHON` environment variable. When neither is set, the reference reads the interpreter from the preflight manifest (`usd_convert_cad` runtime), then falls back to the interpreter running the script.

## Inputs

Collect a source file, an output directory, and optionally the converter interpreter via `--usd-convert-cad-python` (or `USD_CONVERT_CAD_PYTHON`).
Supported source suffixes come from the upstream Supported Formats table in the
`usd-convert-cad` SKILL.md (`skills/omniverse-cad-to-usd/SKILL.md`). Because the
wheel does not expose a machine-readable format registry, `run.py` reads that
table directly from a checkout of the repo and resolves the SKILL.md in this
order:

1. `--usd-convert-cad-skill <path-to-SKILL.md>`
2. `USD_CONVERT_CAD_SKILL` (SKILL.md file or a checkout directory)
3. `--usd-convert-cad-root <checkout>`
4. the preflight manifest's `usd_convert_cad` upstream checkout
5. `USD_CONVERT_CAD_ROOT`
6. the shared upstream checkout (`OMNIVERSE_CAD_TO_SIMREADY_UPSTREAM_ROOT/usd-convert-cad`)

When none of these is reachable (for example, a fully offline run), `run.py`
falls back to a built-in snapshot of the table (`SUPPORTED_CAD_SUFFIXES`), so
conversion is never blocked purely by a missing checkout. Examples such as
`.stp`, `.step`, `.igs`, `.iges`, `.dgn`, `.ifc`, `.ifczip`, `.jt`, and
proprietary CAD files route to `usd-convert-cad`, never to a substitute
converter. Mesh/scene formats also route here when the table lists them as
supported; otherwise they are reported unsupported rather than sent to
`usd-convert-asset`.
The legacy backend-selection argument (`--backend`) is still accepted for
compatibility but ignored; the wheel selects its converter internally.
`--usd-convert-cad-root` now selects the SKILL.md checkout (see above) instead of
a conversion runtime.

## Dependency Check

Require:

- The manifest-pinned `usd-convert-cad` wheel installed into a Python 3.12 environment
  (`python -m pip install 'usd-convert-cad>=0.4.0,<0.5'`). If the wheel is hosted on an NVIDIA
  package index, add it, for example `--extra-index-url https://pypi.nvidia.com`.
- An isolated interpreter for that wheel (its bundled `pxr` can conflict with
  another OpenUSD in a shared interpreter), exposed via `--usd-convert-cad-python`,
  `USD_CONVERT_CAD_PYTHON`, or the preflight manifest.

Do not silently install missing dependencies. If the wheel is not importable in
the resolved interpreter, run the wrapper and preserve its blocked conversion
report with the install hint. `check_dependencies.py` verifies the wheel imports
(`import usd_convert_cad; print(usd_convert_cad.get_version())`) and is the CAD
readiness gate before batching per-asset conversions.

Check dependencies with:

```bash
python3 scripts/check_dependencies.py --report dependency-check.json
```

## Conversion Workflow

1. Confirm the source asset exists.
2. Confirm the source suffix appears in the `usd-convert-cad` SKILL.md Supported Formats table (parsed live from the resolved checkout, with the built-in snapshot as fallback).
   On Linux aarch64, reject `.dwg`, `.dxf`, `.rvt`, and `.rfa` before invoking
   the wheel because the upstream DWG/Revit readers are unavailable there.
3. Resolve the converter interpreter from `--usd-convert-cad-python`, `USD_CONVERT_CAD_PYTHON`, or the preflight manifest.
4. If the wheel is not installed or does not match `upstream-versions.lock.json`, follow the generated install hint for the manifest-pinned version in an isolated Python 3.12 environment.
5. Run this reference's portable script. It invokes `python -m usd_convert_cad -i <source> -o <output_dir>/<stem>.usd` with the resolved interpreter.
6. Treat the converter exit code as authoritative: exit `0` with the expected USD present is success; non-zero or a missing output is a failure with the converter's stderr recorded in the report.
7. If USD is generated, hand it to `validate-usd-minimum`.
8. If blocked, report the exact failure, such as an uninstalled or unimportable wheel, a wrong Python version, an unsupported source format, a conversion error, or a CAD license dependency.

## CLI Pattern

Examples use paths relative to this reference directory. Options after the
wrapper arguments are forwarded to the installed converter. For format support
and detailed behavior, see [0.4 Output and Workflow Changes](#04-output-and-workflow-changes),
[Constraint Support](#constraint-support), and [Known Caveats](#known-caveats).

### Basic Conversion

Default STEP conversion (uses `USD_CONVERT_CAD_PYTHON` or the current interpreter):

```bash
python3 scripts/run.py asset.step output_dir \
  --report output_dir/conversion.json
```

Explicit converter interpreter:

```bash
python3 scripts/run.py asset.jt output_dir \
  --usd-convert-cad-python /path/to/.venv/bin/python \
  --report output_dir/conversion.json
```

### Converter Options

Forward documented converter options straight through to the wheel:

```bash
python3 scripts/run.py asset.jt output_dir \
  --report output_dir/conversion.json \
  --tess-lod 4 --no-materials
```

MaterialX/OpenPBR output with a Preview Surface fallback:

```bash
python3 scripts/run.py asset.step output_dir \
  --report output_dir/conversion.json \
  --material-type preview-surface-materialx
```

Read supported assembly constraints and author fixed joints or Contact physics:

See [Constraint Support](#constraint-support) for supported formats and physics limitations.

```bash
python3 scripts/run.py assembly.sldasm output_dir \
  --report output_dir/conversion.json \
  --read-constraints
```

Select a Creo simplified representation and omit excluded components:

```bash
python3 scripts/run.py assembly.asm output_dir \
  --report output_dir/conversion.json \
  --view-layer-name REP_FOR_EXPORT --filter-style omit
```

The converter reads required view data automatically; no separate PMI option
is needed. Use the actual representation name from the source assembly.

Restore prototypes for unique parts, or explicitly omit UVs and textures:

```bash
python3 scripts/run.py assembly.step output_dir --prototype-all-parts
python3 scripts/run.py textured.jt output_dir --no-texture-coordinates
```

### Final USDZ Export

Use USDZ only when requested as a final deliverable. Keep editable `.usd`
while downstream stages author materials and physics; see [Known Caveats](#known-caveats).

```bash
python3 scripts/run.py asset.step output_dir \
  --output-extension .usdz \
  --report output_dir/conversion.json
```

### Running from Another Directory

Use the installed reference path:

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/convert-to-usd/references/usd-convert-cad/scripts/run.py asset.step output_dir --report output_dir/conversion.json
```

## Output Format

This repo normalizes the conversion into the shared conversion report contract and includes:

- `source_asset_path`
- `source_format: cad`
- `converter_skill: usd-convert-cad`
- `converter_tool: usd-convert-cad`
- `converter_command`, the `python -m usd_convert_cad -i <input> -o <output>` invocation (plus any forwarded converter options)
- `output_directory`
- `output_usd_path`
- `generated_files`
- `sidecar_inputs`, including the resolved converter interpreter
- `warnings`, including the resolved interpreter and installed wheel version
- `errors`
- `next_step: validate-usd-minimum`

The wheel writes only the requested USD output (and any sidecars the chosen USD format implies); it does not emit a separate JSON status report.

## 0.4 Output and Workflow Changes

The tested baseline is the public 0.4.0 wheel; stable patches `>=0.4.0,<0.5`
are accepted by the existing version policy. Check the selected interpreter
with `python -m usd_convert_cad --version` and `--help` before choosing options.

- Source UVs and supported texture images are preserved by default. Keep the
  generated `Textures/` directory with the USD and include it when assembling
  a deliverable. `--no-texture-coordinates` disables both UVs and texture-image
  export. Materials and source UVs are required for texture export.
- Only repeated parts get prototypes by default. Use `--prototype-all-parts`
  when a consumer requires prototypes for unique parts too; this option is
  ignored with `--instancing-style none`. Do not hardcode the 0.3 prototype
  hierarchy in downstream processing.
- Named and nested constraint sets become Scope prims when
  `--read-constraints` is enabled, so joint paths can change. Discover joints
  by USD Physics schemas and their body relationships, not an assumed path.
  The prototype default changes independently of constraint export.
- `--up-axis` changes stage metadata only; it does not rotate geometry. Inspect
  orientation before assignment and follow the workflow's orientation handling
  rather than treating this flag as a geometry correction.

Check the input and requested features against the upstream
[Key Limitations](https://github.com/NVIDIA-Omniverse/usd-convert-cad/blob/v0.4.0/skills/omniverse-cad-to-usd/SKILL.md#key-limitations)
before conversion, and report applicable restrictions with the result. Exit
code zero and an existing file establish conversion success, not preservation
of every source feature or simulation readiness.

## Constraint Support

Constraint export is opt-in and limited by both native CAD format and
constraint type. Geometry-format support does not imply constraint support.
This editable table describes **usd-convert-cad 0.4 USD export**, not the
broader constraint types a source CAD application or the import SDK can read.

| Constraint | CATIA V5 (`.CATProduct`) | NX (`.prt`) | SolidWorks (`.SLDASM`) | Creo (`.asm`) | USD result |
| --- | --- | --- | --- | --- | --- |
| Fix | Supported: Fix | Supported: Fix | Supported: Fix | Not documented | World-anchored fixed joint |
| Fix Together / Bond / Lock | Supported: Fix Together | Supported: Bond | Supported: Lock mate | Not documented | Fixed joints between components |
| Contact | Verify source mapping* | Verify source mapping* | Verify source mapping* | Verify source mapping* | Rigid bodies and convex-hull mesh collisions when supported |
| Distance / Offset | Not exported | Not exported | Not exported | Not exported | No corresponding USD joint |
| Angle / Angle Offset | Not exported | Not exported | Not exported | Not exported | No corresponding USD joint |
| Perpendicular / Normal | Not exported | Not exported | Not exported | Not exported | No corresponding USD joint |
| Parallel | Not exported | Not exported | Not exported | Not exported | No corresponding USD joint |

**Supported** means the mapping is explicitly documented for 0.4.
**Not documented** means the release does not establish support; do not promise
it without verification. **Not exported** refers to this converter's supported
USD mappings, not whether the CAD application can store that constraint.

\* The release documents Contact export but does not publish a per-format
Contact support matrix. Verify that the reader supplies a supported Contact
constraint for the input; do not infer contacts from touching geometry or
assume every CAD application's coincidence/alignment mate maps to Contact.

Named/nested constraint sets are preserved as Scope groups; they are not an
additional joint type. STEP/IGES, mesh formats and other geometry inputs have
no assembly-constraint export guarantee in the documented mapping.
See the public release's [Assembly Constraints mapping](https://github.com/NVIDIA-Omniverse/usd-convert-cad/blob/v0.4.0/docs/concept_mapping.md#assembly-constraints-and-usd-physics-joints)
and [collision limitations](https://github.com/NVIDIA-Omniverse/usd-convert-cad/blob/v0.4.0/LIMITATIONS.md#constraint-groups-and-contact-collisions).

### Physics Limitations

- Supported Contact constraints author rigid bodies and convex-hull mesh
  collisions. Convex hulls can fill openings or concavities and create artificial
  overlaps. Contact export can disable instancing.
- Fixed joints can create rigid bodies without colliders or mass properties.
  Before simulation, provide appropriate collision geometry or explicit positive
  mass and inertia.
- Unsupported constraint types and unresolved targets are dropped. Inspect the
  authored physics before downstream conformance; conversion is not simulation
  validation.
- `--read-constraints` is independent of `--convert-physics-data`.

## Known Caveats

- The `usd-convert-cad` wheel bundles its own OpenUSD and CAD conversion runtime; install it into an isolated Python 3.12 environment so its `pxr` cannot conflict with another OpenUSD distribution.
- Python 3.12 is required by the wheel.
- On Linux aarch64, AutoCAD `.dwg`/`.dxf` and Revit `.rvt`/`.rfa` inputs are
  unsupported by the upstream wheel and are reported as a platform limitation.
- USDZ (`.usdz`) export is supported with `--output-extension .usdz`, but it
  requires monolithic conversion (`--composition-style none`, the upstream
  default). When `--material-type preview-surface-omnipbr` is requested, the
  upstream converter switches to Preview Surface because OmniPBR materials are
  not packageable.
- Keep the default `.usd` output while continuing through SimReady conformance
  and property-authoring stages. A sealed USDZ package is opt-in and best used
  as a final export because downstream steps cannot rewrite its prims in place.
- `--material-type preview-surface-materialx` authors an OpenPBR MaterialX
  network for the `mtlx` render context and includes a Preview Surface fallback.
- Assembly constraints have format/type limits and require physics review; see
  [Constraint Support](#constraint-support).
- Texture export uses `st`, repeat wrapping and no texture transform. Alternate
  UV selections, factors and layered maps are limited. Standalone opacity or
  occlusion, height bump, specular/glossiness, clearcoat and environment maps
  are unsupported. `BLEND` image alpha and `MASK` with non-unit scalar opacity
  are skipped. Inspect appearance before claiming texture fidelity.
- Full source PBR properties are preserved only for glTF/GLB; other formats
  preserve basic colors and assignments rather than the full material model.
- DWG/DXF model-space linework requires `--convert-curves`; paper-space layouts
  and text, dimensions and annotations as text are not preserved.
- Revit Rooms and Spaces are not exported. Files of 2 GB or larger may fail,
  nested families can flatten, and pipe catalog elements may look faceted.
  See the upstream [limitations](https://github.com/NVIDIA-Omniverse/usd-convert-cad/blob/v0.4.0/LIMITATIONS.md)
  for restrictions and workarounds.
- Proprietary CAD formats can require CAD Converter licensing.
- Detailed converter option names must come from the upstream skill or `usd-convert-cad --help` for the installed version.
- A successful CAD conversion does not imply simulation readiness.
