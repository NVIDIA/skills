# SimReady Conform Profile

The upstream links below are navigation aids. Execute the exact checkout ref
from `upstream-versions.lock.json`, even when browser access is available. Use
`${PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT:-$HOME/.physical-ai-skill-hub/upstreams}`
for the checkout, with `SIMREADY_FOUNDATION_ROOT` as the per-repository override.

## When to Use

Use this router reference after USD conversion and property assignment, before
`simready-validate`. It chooses the SimReady feature-level conformance skill
that should repair a failing profile requirement.

This reference ships a narrow `scripts/run.py` router for deterministic
workflow handoff and report generation. It should not be treated as the source of
truth for canonical FET instructions. The source of truth is the SimReady
Foundation repository:

```text
https://github.com/NVIDIA/simready-foundation/tree/v2026.08.0
```

Do not copy upstream FET skill instructions, requirement summaries, validators,
or repair policy into this repo. If browser or raw-file access is unavailable,
use a local checkout and read the upstream `SKILL.md` file directly.

## Prerequisites

- Python 3.12 and `uv` (per repo `README.md`).
- A required `.usd`, `.usda`, `.usdc`, or `.usdz` asset after conversion and
  property assignment.
- OpenUSD Python APIs (`pxr.Usd`, `pxr.UsdGeom`) for local helper scripts when
  they are used.
- A SimReady Foundation checkout at
  `${SIMREADY_FOUNDATION_ROOT:-$PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT/simready-foundation}`
  or `$HOME/.physical-ai-skill-hub/upstreams/simready-foundation`,
  checked out to the exact ref in `upstream-versions.lock.json` (see `git_upstreams.simready_foundation` in the lock).

## Scope

This reference owns only Omniverse CAD-to-SimReady routing, report handoff, and local helper
selection. Upstream SimReady Foundation owns feature-level conformance behavior.

## Upstream Skills

Resolve upstream skill files from:

```text
$SIMREADY_FOUNDATION_ROOT/skills/<skill-name>/SKILL.md
```

Use this mapping when routing validation failures:

| Requirement area | Upstream Foundation skill |
|---|---|
| Core metadata, sidecar JSON, asset naming, and package layout failures | `simready-foundation-conform-fet-000-standard` |
| Minimal/base-neutral USD feature failures | `simready-foundation-conform-fet-001-standard` |
| Rigid-body physics failures | `simready-foundation-conform-fet-003-standard` |
| Multibody physics failures | `simready-foundation-conform-fet-004-standard` |
| Prop grasp vector failures for `GSP.001` | `simready-foundation-conform-fet-005-standard` |
| Semantic presence / `SL.001` | `simready-foundation-conform-fet-011-standard` |
| Material semantics / `SL.MAT.001` | Selected `features/FET_011_RTX.md` (no sibling RTX SKILL at this pin); use the existing USD semantics API |
| Thumbnail / `SR.002`, provenance / `SR.004` | `simready-foundation-conform-fet-033-standard`; thumbnail production uses local `render-usd` then assembly |
| Root transform / `VG.025` and unit repair | Selected `simready-foundation-conform-fet-001-standard` Unit Repair Policy |
| Material failures | `simready-foundation-conform-fet-006-standard` |
| Nonvisual material failures | `simready-foundation-conform-fet-007-standard` |
| Robot core profile failures | `simready-foundation-conform-fet-021-isaac` |
| Robot material failures | `simready-foundation-conform-fet-023-isaac` |
| Base articulation failures | `simready-foundation-conform-fet-024-standard` |

The matching branch URLs are:

```text
https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-000-standard/SKILL.md
https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-001-standard/SKILL.md
https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-003-standard/SKILL.md
https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-004-standard/SKILL.md
https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-005-standard/SKILL.md
https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-006-standard/SKILL.md
https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-007-standard/SKILL.md
https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-021-isaac/SKILL.md
https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-023-isaac/SKILL.md
https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-024-standard/SKILL.md
```

## Local Helper Policy

Some legacy reference-local scripts remain only as narrow report-producing
helpers for the Omniverse CAD-to-SimReady workflow. They are not the FET skill source of truth.
Before running one, read the matching upstream Foundation skill and make sure the
helper still matches the selected profile requirement.

Do not add new copied FET docs to this repo. If a needed repair is fully covered
by an upstream Foundation script, run the upstream script from the Foundation checkout
instead of adding another local implementation here.

## Inputs

Collect:

| Input | Requirement |
|---|---|
| `usd_asset` | Required `.usd`, `.usda`, `.usdc`, or `.usdz` asset after conversion and property assignment. |
| `output_root` | Required or inferred directory for conformance outputs and reports. |
| `simready_profile` | Selected SimReady profile. Default to `Robotics-Prop` for generic props unless the user names another profile. |
| `profile_version` | Selected profile version. Omit to select the highest non-draft stable version in the installed release. |
| `validation_report` | Preferred JSON report from `simready-validate`, used to identify failing feature and requirement IDs. |
| `source_asset` | Optional provenance path for metadata. |
| `grasp_target_prim` | Optional prim path for grasp-vector placement. |
| `grasp_points` | Optional explicit grasp vector points. |

For `.usdz`, Core metadata repair may be sidecar-only, but feature repairs that
must author USD prims cannot rewrite a sealed package. Report that limitation
and ask for or produce an unpacked USD-family asset when prim-level repair is
required.

## Profile Policy

Default behavior for current profiles:

| Profile family | Conformance routing |
|---|---|
| `Robotics-Prop` | Route Core failures to `simready-foundation-conform-fet-000-standard`; route `GSP.001` or FET005 failures to `simready-foundation-conform-fet-005-standard`; route material and physics failures to their matching upstream FET skills. |
| `Robot-Body` | Route Core failures to `simready-foundation-conform-fet-000-standard`; route robot schema, robot material, articulation, and physics failures to the matching upstream robot or physics FET skills. Do not add prop grasp vectors unless the user explicitly asks or validation identifies a matching requirement. |
| Unknown or custom profile | Run profile validation or inspect the failing feature IDs before choosing upstream FET skills. |

Prefer explicit user intent over defaults. Do not guess destructive edits or
overwrite source files.

## Instructions

1. Confirm the USD asset exists.
2. Select the profile and profile version.
3. Read the relevant upstream Foundation skill before authoring any repair.
4. Route Core metadata, naming, and layout failures to
   `simready-foundation-conform-fet-000-standard`.
5. Inspect the latest staged USD metadata before final profile validation. If
   `metersPerUnit` is present but not `1.0`, or validation reports `UN.007`,
   route to `simready-foundation-conform-fet-001-standard` before later feature repairs.
6. Route the next failing feature to the matching upstream FET skill. For
   `GSP.001`, use `simready-foundation-conform-fet-005-standard` because it
   owns the visual/semantic grasp decision. For `RB.MB.001` or `FET004_BASE_*`,
   use `simready-foundation-conform-fet-004-standard`; count actual
   `UsdPhysics.RigidBodyAPI` prims and inspect existing component colliders or
   part roots. If there are at least two reusable candidates, run the FET004
   flow instead of marking the profile gate not applicable. If there is only one
   mesh component or one `GeomSubset` component, let `simready-validate` report
   `RB.MB.001` as a non-blocking ignored issue.
7. Preserve every JSON report and summarize each authoring step as pass, fail,
   skipped, or blocked.
8. Stop at the first failed authoring step unless the user asks for best-effort
   continuation.
9. The router runs `scripts/final_fixups.py` only after earlier steps succeed.
   A blocking unit check stops the run before final fix-ups. On the flattened
   stage it removes colour-space opinions on empty or 8-bit base-colour inputs
   (the renderer reads them as sRGB) and sets other non-raw texture inputs to
   `raw` (VM.TEX.002). It binds the single physics material to colliders that
   lack `material:binding:physics` (PMT.001). It writes crate data to
   `final/<asset>/simready_usd/<asset>.usd` under `--output-dir`, alone in its folder
   (NP.005); the pinned validator evaluates no features for a `.usdc` root.
   Every change is listed in `final-fixups/final-fixups.json`.
10. Hand off the router's `output_usd_path` to `simready-validate`.

The report keeps `failed_requirements` from the input validation report
(`failed_requirements_scope` is `input_validation_report`). A requirement such as
`NP.005` can also appear in `requirements_repaired` when its repair is verified.
Use the validation report for the exported USD to determine remaining failures.

## Command Patterns

Resolve the Foundation checkout before following any FET skill:

```bash
export PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT="${PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT:-$HOME/.physical-ai-skill-hub/upstreams}"
export SIMREADY_FOUNDATION_ROOT="${SIMREADY_FOUNDATION_ROOT:-$PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT/simready-foundation}"
# Check out git_upstreams.simready_foundation.ref from upstream-versions.lock.json;
# the links above are navigation aids, not a second source of release pins.
```

Read the upstream skill selected by this router:

```bash
sed -n '1,220p' "$SIMREADY_FOUNDATION_ROOT/skills/simready-foundation-conform-fet-005-standard/SKILL.md"
```

Run the local router when you already have a validation report, or before final
validation to apply Core repairs and check the profile's unit policy.
Selecting `--repair UN.007` requests a check. Robotics-Prop requires `VG.025`,
so non-metre inputs such as `metersPerUnit = 0.01` return `BLOCKED`. Follow
the FET001 handoff to re-export in metres or rescale the authored data,
verify dimensions and physics distances, then rerun conformance:

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/simready-conform-profile/scripts/run.py \
  /path/to/output_dir/physics/output_physics.usd \
  --output-dir /path/to/output_dir/conform/profile \
  --validation-report /path/to/output_dir/validation/simready-profile.json \
  --profile Robotics-Prop \
  --source-asset /path/to/source.step \
  --pipeline-step usd-convert-cad \
  --pipeline-step content-workflow-material \
  --pipeline-step content-workflow-physics \
  --report /path/to/output_dir/conform/profile/simready-conform-profile.json
```

For `GSP.001`, pass at least two explicit `--grasp-point x,y,z` values selected
from visual evidence. Without explicit points, the router records FET005 as
blocked instead of authoring a placeholder grasp line.

Run upstream scripts from the Foundation checkout when the upstream skill provides
them. For example, after visual review has selected explicit grasp points:

```bash
uv run --python 3.12 python "$SIMREADY_FOUNDATION_ROOT/skills/simready-foundation-conform-fet-005-standard/assets/scripts/author_grasp_line.py" \
  /path/to/output_dir/conform/metadata/asset.usda \
  --output /path/to/output_dir/conform/grasp/asset.usda \
  --name grasp_identifier_01 \
  --point=-0.05,0.0,0.0 \
  --point=0.05,0.0,0.0 \
  --rationale "vision-reviewed graspable region" \
  --report /path/to/output_dir/conform/grasp/author-grasp-line.json
```

Then validate:

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/simready-validate/scripts/run.py /path/to/output_dir/conform/grasp/asset.usda \
  --profile Robotics-Prop \
  --foundation-root "$SIMREADY_FOUNDATION_ROOT" \
  --report /path/to/output_dir/validation/simready-profile.json
```

## Output Format

The workflow summary should include:

| Field | Meaning |
|---|---|
| `input_usd_path` | USD path received by this workflow. |
| `output_usd_path` | Latest authored USD path after conformance. |
| `simready_profile` | Selected profile name. |
| `profile_version` | Selected profile version. |
| `upstream_skill` | Upstream Foundation skill name and URL used for each repair. |
| `steps` | Ordered FET conformance step results. |
| `reports` | Paths to each selected feature repair JSON report. |
| `passed` | Whether all required conformance steps passed. |
| `next_step` | Usually `simready-validate`. |

## Required Artifact and Fact Handoffs

The router reports `upstream_handoffs` for SR.002, SR.004, SL.001,
SL.MAT.001, UN.006 and VG.025. These are pending authoring work, never repairs or
profile passes; follow them before rerunning the same final asset gate. Execute
all upstream sources from the lock-selected checkout, even when a navigation
URL says `main`. Missing caller facts are input blockers, not missing renderers
or metadata frameworks.

- **SR.002:** use `../render-usd/README.md`, then assembly and the final asset
  gate in `../workflow.md`. `usd-cli render --res 256x256` can produce the
  canonical-sized PNG. Native SR.002 checks the canonical file path; local
  assembly also checks that image pixels are nonblank. Retain real asset imagery.
- **SR.004:** read
  https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-033-standard/SKILL.md
  and execute its bundled `assets/scripts/extract_simready_metadata.py` in the
  validation interpreter. Use `--dry-run` first; then `--output <staged.usd>`
  with repeated `--set KEY=VALUE` for known `author`, `asset_name`, `asset_type`,
  `asset_license`, `category`, `source_file`, `usd_date_generated`, and Qcode
  when not already derivable. Preserve the selected profile's USD/sidecar union
  without duplicate fields. Resolve `needs_input` even if the helper exits zero.
  Derive extents/count from the accepted stage and mass from authored
  `UsdPhysics.MassAPI`; `--set` writes strings and must not be used to supply
  typed mass, count or extents. Missing physical facts stay blocked.
- **SL.001:** read the selected
  https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-011-standard/SKILL.md
  and use accepted class labels, Qcode and prim scope from the asset or caller.
- **SL.MAT.001:** follow
  https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/nv_core/tiers/simready_foundation_tier_core/simready/foundation/tier_core/features/FET_011_RTX.md
  separately from Standard. The pinned USD exposes
  `UsdSemantics.LabelsAPI.Apply(material_prim, "material").CreateLabelsAttr()`;
  set the nonempty token array to accepted material labels on every Material,
  including physics Materials, with no time samples. Do not invent labels.
- **UN.006:** hand off the up-axis failure to FET001 Standard. Confirm the
  intended orientation and re-export in the profile's coordinate system.
  Changing only the axis label can change how the asset is interpreted.
  Rerun validation before accepting the result.
- **VG.025 / UN.007:** follow
  https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-001-standard/SKILL.md
  Unit Repair Policy. Prefer meter-unit re-export or staged authored-data
  rescaling when the selected contract forbids root scale. Preserve composed
  bounds in meters and physics distances. The local helper blocks that root-scale
  strategy instead of producing a new VG.025 defect. For a legacy/custom contract,
  provide its audited catalog with `--profile-spec-root`; the helper must
  inspect the selected requirements. An unknown contract remains blocked. Metadata-only edits do not
  preserve physical size unless coordinates already use the target unit.

## Limitations

- This reference does not predict material, physics, or texture properties.
- This reference does not perform final validation; run `simready-validate`
  after conformance authoring.
- For `.usdz`, Core metadata repair may be sidecar-only, but feature repairs
  that must author USD prims cannot rewrite a sealed package.
- Do not guess destructive edits or overwrite source files.
- Do not copy upstream SimReady Foundation FET skill docs into this repo.

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Foundation skill file is missing | `SIMREADY_FOUNDATION_ROOT` points to the wrong checkout or revision | Check out `https://github.com/NVIDIA/simready-foundation` at the exact ref in `upstream-versions.lock.json`. |
| Sealed `.usdz` cannot be repaired in place | Feature repairs that author USD prims cannot rewrite a sealed package | Produce or request an unpacked USD-family asset before running prim-level repair. Core metadata repair may still proceed sidecar-only. |
| `GSP.001` failure reported as final without classification | Vision-capable inspection or explicit grasp points were not available | Route to upstream `simready-foundation-conform-fet-005-standard`. If neither vision nor explicit points are available, report the FET005 step as `blocked`. |
| `RB.MB.001` failure reported after Physics Agent | The USD has fewer than two `UsdPhysics.RigidBodyAPI` prims, even if it has many visual or collider prims | Route to upstream `simready-foundation-conform-fet-004-standard` when there are at least two existing component colliders or part roots that represent source parts. If the asset has only one mesh component or one `GeomSubset` component, `simready-validate` treats `RB.MB.001` as non-blocking and preserves it under `ignored_issues`; do not invent geometry. |

## Pass/Fail Policy

Fail when:

- the input USD asset does not exist
- the selected upstream Foundation skill cannot be found
- the selected feature repair fails
- a required conformance step cannot run because the asset format is unsupported
- the output path would overwrite without explicit `--force`

Skip when:

- a profile family does not require a conformance action, such as prop grasp
  vectors on a robot body profile
- the user explicitly asks to defer a feature repair such as grasp vectors or
  metadata

Warn when:

- the Foundation checkout does not match the lock
- profile-specific requirements are unknown and only Core metadata repair was
  authored
- a grasp placement needs visual evidence or user-approved explicit points
- `.usdz` input prevents in-package grasp vector authoring

## Next Steps

After conformance authoring passes, run `simready-validate` with the selected
profile and the same Foundation checkout. If validation still fails, use the failed
requirement IDs to decide whether to rerun the upstream FET skill with better
parameters or add a new upstream SimReady Foundation skill.
