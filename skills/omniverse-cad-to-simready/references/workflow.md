# CAD to SimReady Workflow Reference

For a mixed intake folder, list original sources, unsupported files, existing
USD inputs and prior conversion outputs separately. Check the output path in
a nearby `conversion.json` against the actual USD, resolving relative paths
from the report directory. A matching successful report identifies prior
output. A shared filename alone cannot establish that history. If the report
is unreadable or ambiguous, say the origin is unknown. Ask the user to select
one input before reuse or conversion. For unitless geometry, confirm the
intended units before proceeding.

## Inputs

Collect these inputs before running:

| Input | Requirement |
|---|---|
| `source_asset` | Required path to a source asset or existing USD asset. |
| `output_root` | Required or inferred directory for generated USD, reports, and intermediate outputs. |
| `simready_profile` | Optional formal SimReady Foundation profile. Prefer `Robot-Body` for URDF/MJCF robots and `Robotics-Prop` for generic CAD or mesh props unless the user names another profile. |
| `profile_version` | Optional SimReady profile version. Omit to select the highest non-draft stable version in the installed release. |
| Asset context intent | Whether to run web-backed asset identification before conversion and property assignment. Default to run when web search is available. Asset context research and agentic assignment can send asset names, metadata or renders to external search and LLM services; say so first, and skip both when the user marks the source confidential or opts out. |
| Best effort intent | Default false. Set `best_effort_requested=true` only from an explicit user request. Continue independent diagnostics on the last accepted USD; dependent stages stay blocked, and readiness/acceptance gates are never waived. Without a meaningful USD, stop. |
| Property assignment intent | Whether to run, skip, or block on Content Agents material and physics assignment. Default to `run` for end-to-end SimReady requests; skip only when the user explicitly requests conversion-only, validation-only, or no property assignment. |
| Property assignment mode | `agentic` for all Content Agents capabilities. See `content-agents/agentic.md` for separate checkout/runtime readiness. |
| Material library and runner | For agentic assignment, resolve a real `materials.yaml` and the selected authenticated Codex/Claude runner; preserve native acceptance evidence. |
| Conformance inputs | Optional metadata values, grasp target prim, or explicit grasp points for `simready-conform-profile`. |
| Preview intent | Optional visual preview request for `render-usd` after conversion, conformance, or successful validation. When the user asks to render final results, this is a required output artifact, not a best-effort diagnostic. |
| Package inputs | Optional package name, version, license, asset name, thumbnail, and backend for `assemble-package-source` plus `nv-core-package-sample`. |
| Package roots | Optional URDF package mappings when mesh references use `package://`. |
| Preflight manifest | Optional existing `PHYSICAL_AI_PREFLIGHT_MANIFEST`. If absent, run the `preflight` reference for the selected workflow targets before downstream stages. |

If a required sidecar path is missing, stop and report the blocked dependency.
Do not move or rewrite source assets unless the user explicitly asks.

## Minimum Viable Scope

Conversion-only is a valid workflow request. Set `property_assignment_intent=skip`
and omit Content Agents tooling when rendering is also out of scope.

- **Native Windows** supports conversion only. If the request includes
  enrichment, validation, conformance, rendering or packaging, stop before
  preflight and direct the user to Linux or WSL2. For a conversion request
  check only the selected converter, use `convert-to-usd`, then return the
  output and report. Do not run `validate-usd-minimum` or start another stage.
- **Linux or WSL2** conversion-only requests use `convert-to-usd` followed by
  `validate-usd-minimum` after successful conversion.
- **Physics only on an existing USD** starts with the parent
  [CAD skill](../SKILL.md). On a supported assignment host, keep the original
  USD as input, check the selected tooling and minimum USD viability, and
  follow [Physics](content-agents/references/content-workflow-physics/README.md)
  with its required simulation and review. Return the accepted Physics USD
  and evidence. Skip conversion, Material and any unrequested downstream stages.

Treat a Gaussian splat conversion request as conversion-only unless the user
explicitly requests a SimReady asset. A converted splat contains visual
particle-field data, not simulation geometry. For an explicit SimReady request,
require separate simulation geometry before property assignment, conformance,
or physics validation. Do not invent proxy meshes or colliders.

## Source Routing

| Input | Conversion route |
|---|---|
| `.urdf` | `urdf-usd-converter` through `convert-to-usd` |
| MuJoCo XML (MJCF) `.xml` | `mujoco-usd-converter` through `convert-to-usd` |
| General 3D asset `.fbx`, `.obj`, `.gltf`, `.glb`, `.stl`, or ordinary `.ply` | `usd-convert-asset` through `convert-to-usd` (tested baseline: 2.0.0) |
| CAD-native inputs, including `.dae` where supported by the CAD converter | `usd-convert-cad` through `convert-to-usd` when its upstream probe reports support |
| Gaussian splat `.ply` or `.spz` | `usd-convert-gsplat` through `convert-to-usd` |
| Existing `.usd`, `.usda`, `.usdc`, or `.usdz` | Skip conversion and validate directly |

For `.ply` input, preflight and the converter references inspect the PLY header
for Gaussian splat properties. Nonstandard splat PLY input requires explicit
`--source-format gsplat` or `--conversion-tools usd-convert-gsplat` preflight
scope.

NVIDIA-backed source formats route through the `usd-convert-cad` reference and
must delegate to the standalone `usd-convert-cad` wheel only, including the
suffixes listed in the upstream Supported Formats table in the `usd-convert-cad`
SKILL.md (`skills/omniverse-cad-to-usd/SKILL.md`). The `usd-convert-cad`
reference probe parses that table live from a checkout of the repo (with a
built-in snapshot as an offline fallback), so upstream format changes are picked
up automatically. If the wheel is not installed or importable in the resolved
Python 3.12 interpreter, or conversion or licensing support is unavailable, mark
conversion blocked rather than substituting another converter.

## Workflow

1. Confirm the source asset path exists and resolve output scope.
2. Resolve `property_assignment_intent` (`run` by default for end-to-end work)
   and `property_assignment_mode` (`agentic` by default). Skip assignment only
   when explicitly requested or when the request is conversion-only/validation-only.
   A Gaussian splat conversion request is conversion-only unless the user
   explicitly requests SimReady processing.
3. Run local preflight for the requested conversion/validation stages and the
   `content-agents` tooling target when assignment, Texture or rendering is
   needed. Source its env and keep `PHYSICAL_AI_REQUIRE_PREFLIGHT=1`.
4. Follow `content-agents/agentic.md` for upstream runner authentication,
   palette, usd-cli OVRTX readiness and selected simulation/generator checks.
   Tooling readiness is not domain execution readiness.
5. Use only the locked v0.6 agentic capabilities. Do not deploy containers,
   probe legacy REST services, or fall back to fixed-pipeline operations.
6. Run `identify-asset-context` (`identify-asset-context/README.md`) on the
   original source asset when web search is available or when
   material/physics assignment will run.
   Preserve local inspection and research reports.
7. Detect the input format and choose the concrete conversion route through
   `convert-to-usd`.
8. Run `convert-to-usd` when needed and capture the generated USD
   path from its report. For existing USD input, skip conversion and use the
   source path as the USD path. For CAD 0.4 output, keep `Textures/` and any
   referenced layers with the USD. Discover prototypes and USD Physics joints
   from the composed stage rather than assuming 0.3 paths. If Contact physics
   was requested, inspect existing rigid bodies and convex-hull colliders before
   physics assignment or conformance; they can fill concavities and do not
   establish simulation readiness. See `convert-to-usd/references/usd-convert-cad/README.md`.
9. Run `validate-usd-minimum` on the converted or existing USD
   before expensive downstream work. Use this only as a viability gate before
   assignment. If the report or USD metadata shows `metersPerUnit != 1.0` or
   another repairable profile issue, record it for the post-assignment
   conformance pass instead of running FET001 or any other FET helper now.
   For Gaussian splat USD, block an explicit SimReady request here when no
   separate simulation geometry exists. Do not pass visual particle-field data
   to property assignment or physics conformance as simulation geometry.
   Physical size is the exception: when `physical_size_plausible` fails for an
   STL, OBJ or PLY source, decide the source unit before assignment. Run
   `convert-to-usd/scripts/declare_source_units.py <converted.usd>
   --suggest-for-size MIN MAX` with the asset context's `expected_size_m`. If it
   reports one `suggested_unit`, re-run `convert-to-usd --source-units <unit>`
   and step 9 again, and record the unit and its evidence in the report.
   Otherwise ask the user for the unit. Never start property assignment on an
   implausible size: Physics simulates the wrong scale.
   STL, OBJ and PLY carry no up axis either. Run the same script with
   `--suggest-up-axis` and compare its `resting_face` with the asset context's
   `resting_orientation`. When they agree and it suggests an up axis that differs
   from the stage's, re-run `convert-to-usd --source-up-axis <axis>` (together
   with `--source-units`). This declares `upAxis` without moving coordinates;
   SimReady profiles expect Z-up. If they disagree, or the object rests on a side
   that needs a rotation, ask the user before assignment.
10. Follow the selected route in `content-agents`. By default run upstream
    `content-workflow-material`, then `content-workflow-physics`. For requested Texture use
    `content-workflow-texture` focused operations and outer visual review. Forward context guidance through
    the upstream reference/instruction inputs. Each skill owns its authoring,
    optimizer decisions, evidence and acceptance loop. Do not transplant REST
    upload cleanup or composed-workflow canonicalization/flattening helpers.
11. Require each domain's accepted durable USD and native evidence before the
    next stage. Preserve the native status, reports, run directory and exact
    output identity in the local summary. A zero exit code or `completed` alone
    does not establish assignment success. Keep the accepted Physics USD as
    the simulation handoff. Retain the accepted Texture published asset separately unless the user
    selects it for validation; do not assume the output is always USDZ.
12. Run `simready-conform-profile` on the latest simulation USD
    path. Preserve each selected FET repair report and use the router's
    `output_usd_path` (its final fix-ups write `final/<asset>/simready_usd/<asset>.usd`) for
    the next stage. Always inspect the latest assignment-authored USD's
    `metersPerUnit` before final profile validation; if it is not `1.0`, route
    through upstream `simready-foundation-conform-fet-001-standard` in this
    post-assignment conformance pass so `UN.007` is repaired before later
    profile gates. For prop profiles,
    do not defer a detected or expected `GSP.001` failure by default: route it
    through upstream `simready-foundation-conform-fet-005-standard` and
    either author a vision-selected grasp line or record an explicit FET005
    blocked report when visual evidence or a vision-capable agent is
    unavailable.
13. Run validation gates on the conformed USD:
    `omni-asset-validate`,
    `omni-asset-validate-geometry`,
    `omni-asset-validate-physics`, and
    `simready-validate`.
14. If `simready-validate` reports a repairable SimReady requirement, rerun the
    relevant upstream conformance skill and then rerun all four gates from
    step 13 on the newest authored USD. Allow at most two repair cycles per requirement;
    stop early when a cycle authors no change or the same finding repeats, then
    report `needs_rerun`. Follow `simready-conform-profile/README.md` for
    explicit SR.004, SL.001, SL.MAT.001 and VG.025 handoffs; resolve required
    facts before retrying instead of repeating an unsupported local helper.
    For `GSP.001`, use upstream
    `simready-foundation-conform-fet-005-standard`: generate or collect
    visual evidence, choose explicit grasp points only when a vision-capable
    agent can inspect that evidence, and call the upstream
    `author_grasp_line.py` after the point decision. If the current agent is
    terminal-only or the points are not supplied, record the FET005 step as
    `blocked` with the render/evidence paths and do not author a bounds-only
    placeholder line. For `RB.MB.001`, use upstream
    `simready-foundation-conform-fet-004-standard`: inspect the actual
    `UsdPhysics.RigidBodyAPI` prims, not just visual prim count. If the latest
    Physics output has existing component colliders or part roots that
    represent source parts, FET004 should move or add rigid-body schemas to
    those existing candidates and rerun validation. If the asset has fewer than
    two reusable physical body candidates, rely on the `simready-validate`
    single-component policy to treat `RB.MB.001` as non-blocking when the USD
    has only one mesh component or one `GeomSubset` component; otherwise report
    FET004 as blocked or not applicable instead of inventing geometry.
15. Run `render-usd` on the latest USD path when the user requests
    a visual preview, thumbnail, inspection image, final renders or a package, or when
    the selected profile requires `SR.002`. This is a required artifact when
    selected by the profile, even without a preview request. Final
    renders must come from the `render-usd` reference output for the
    final USD being reported. Do not substitute Material Agent or Physics Agent
    HTML report images, generated service thumbnails, screenshots, or earlier
    conversion thumbnails as final render artifacts. For final report renders,
    use the upstream usd-cli session's rendering controls and preserve any
    temporary camera/light edits in a derivative, not the source asset. If `render-usd` returns a blank/uniform image,
    no PNG, or an image of the wrong asset, record render status as
    failed/blocked and troubleshoot or rerun the OVRTX render reference instead
    of silently falling back. Treat render failure as diagnostic only when neither the request nor the
    selected profile requires a render artifact. For a supplied, previously
    accepted thumbnail, preserve its source/inspection evidence and do not
    claim a fresh render was executed.
16. Run `assemble-package-source` when package inputs are available or the
    selected asset profile requires canonical layout/thumbnail artifacts. Use the latest conformed USD as `final_usd`, the final
    `render-usd` PNG as `--thumbnail`, and the workflow
    `output_root` as the two-zone root. This stage creates
    `{output_root}/deliverable/{asset_name}/simready_usd/sm_{asset_name}_01.usd`, places
    the thumbnail under `.thumbs/256x256/`, localizes referenced files, rewrites
    authored asset paths where OpenUSD exposes them, and verifies the assembled
    USD dependencies resolve within `deliverable/`.
17. Rerun all four gates from step 13 on the assembly report's `root_usd_path`,
    using the same resolved profile/version. This final asset-profile gate runs
    after required provenance, labels and thumbnails exist; it supersedes the
    earlier diagnostic result. Retain both results and never substitute package
    validation for this asset gate. If later authoring changes the USD, repeat
    rendering, assembly and final validation for that accepted output.
18. Run `nv-core-package-sample` against the assembly report's
    `deliverable_root` (`{output_root}/deliverable/{asset_name}`), never the
    full workflow output root. Pass
    `--root-usd simready_usd/sm_{asset_name}_01.usd`, write package reports
    under `{output_root}/pipeline/07_package/`, and then run
    `nv-core-package-sample-validation` even when earlier validation gates
    produced findings.
19. Write `omniverse-cad-to-simready-report.md` under `output_root` unless
    the user requests a different path. Include asset identity evidence, stage
    status, selected profile, key output USD paths, structure counts when
    useful, grouped validation failures, warnings, render preview paths, and
    recommended next work.

## Validation Policy

The workflow is blocked only by failures that prevent later stages from using a
meaningful USD artifact or required runtimes: failed selected-mode Content Agents readiness,
unsupported source formats, missing converter dependencies, missing sidecar
assets, invalid minimum USD, property assignment failures, and conformance
authoring failures.

When property assignment will run, deterministic SimReady conformance repairs
are post-assignment work. Do not normalize units, author FET000 metadata, create
grasp lines, or apply FET004 rigid-body fixes before Material/Physics/Texture
Agent calls. The local workflow keeps its post-assignment FET boundary for both modes.
Domain-owned derivative authoring inside the selected Material/Physics skill is
upstream-owned; do not import the separate composed workflow's pre-assignment
FET repairs. Do not import the upstream composed workflow solely to satisfy a domain prerequisite.

Validation failures from Asset Validator, geometry, physics, SimReady profile,
or package validation are not terminal workflow blockers. They mean the asset is
not SimReady-clean yet, but the workflow should continue through remaining
diagnostic gates and put the asset in the rerun/remediation queue. If a
validation command exits non-zero after writing a structured report, parse the
report, record the findings, and continue the workflow.

Packaging can be skipped without failing the asset workflow when the user did
not provide package inputs. If the user asked for a finished package, missing
package inputs are blocked requirements.

## Output Report Fields

The JSON report should include:

| Field | Meaning |
|---|---|
| `source_asset_path` | Original source asset path. |
| `source_format` | Detected format. |
| `best_effort_requested` | Boolean from explicit user intent, default false. Only independent diagnostics may continue; required blocked stages remain blocked. |
| `asset_context_report_path` | Asset identity/context report path when context research ran. |
| `asset_identity` | Likely identity and confidence from the context report. |
| `output_root` | Directory holding stage reports and generated USD output. |
| `output_usd_path` | Generated or existing USD path, when available. |
| `conformed_usd_path` | Latest USD path after `simready-conform-profile`, when available. |
| `simready_profile` | Selected profile, feature, or capability target. |
| `property_assignment_mode` | `agentic`; record each selected upstream capability. |
| `assignment_evidence` | Upstream ref/commit, runner, native statuses, run directories, acceptance evidence and exact accepted output paths. |
| `property_assignment_status` | `passed`, `failed`, `skipped`, or `blocked`. |
| `materialized_usd_path` | USD path after Material Agent, when available. |
| `physics_usd_path` | USD path after Physics Agent, when available. |
| `textured_asset_path` | Accepted Texture publication path; populate `textured_usdz_path` only if the actual asset is USDZ. |
| `render_preview_path` | PNG path produced by `render-usd` for the final reported USD, when requested and available. Do not populate this with Material Agent/Physics Agent report images or thumbnails from earlier stages. |
| `deliverable_root` | Clean package source prepared by `assemble-package-source`, normally `{output_root}/deliverable/{asset_name}`. |
| `assembled_root_usd_path` | Canonical root USD prepared for packaging, normally `deliverable/{asset_name}/simready_usd/sm_{asset_name}_01.usd`. |
| `assembly_report_path` | Assembly report path, normally `{output_root}/pipeline/assembly-report.json`. |
| `package_root` | Package root when packaging ran or was prepared; use the deliverable root, not the pipeline workspace. |
| `package_definition_path` | Package definition path when packaging ran. |
| `markdown_report_path` | Final Markdown report path. |
| `passed` | Overall workflow pass/fail result. |
| `needs_rerun` | Whether the asset completed the workflow but has validation findings, transient runtime failures, or other remediation items. |
| `rerun_reasons` | Validation findings, transient runtime errors, or blocked diagnostics that require later retry/remediation. |
| `steps` | Ordered conversion, assignment, conformance, validation, and packaging step results. |

## Consolidated Report Contract

Emit a consolidated workflow report in Markdown, and include JSON when the
workflow writes structured artifacts. The report must include:

- Overall status: `passed`, `blocked`, `failed`, or `needs_rerun`.
- Request summary: source asset path, detected source format, output root,
  selected SimReady profile/version, and property assignment intent.
- Ordered stage results: stage reference, input artifact, output USD or USDZ
  path, report path, status, blocker reason, and rerun reason when applicable.
- Content Agents mode-specific readiness and property assignment results,
  upstream revision and native acceptance evidence, with service URLs, tokens,
  and credentials redacted.
- Conformance and validation findings grouped by gate, requirement ID, selected
  FET repair reference, repair-loop attempt, and final disposition.
- Final artifacts: final reported USD path, render preview path when requested,
  package root and package validation report when packaging ran, Markdown report
  path, JSON report path when present, and recommended next work.

## Human Approval Points

Ask for explicit approval before destructive or ambiguous operations such as
overwriting source files, modifying vendored assets, applying repairs, stamping
guessed metadata, choosing a package license, or selecting between multiple
equally plausible source assets. Writing into a user-provided output directory
is allowed.

## Next Steps

- If profile validation fails, use `simready-validate`
  details to identify the first missing SimReady requirement.
- If profile validation reports `GSP.001`, rerun
  `simready-conform-profile` through
  upstream `simready-foundation-conform-fet-005-standard`. Complete the
  repair automatically when the agent can inspect visual evidence and select a
  useful grasp region, or with user-provided explicit grasp points. Otherwise
  mark the FET005 handoff blocked so the final report explains why the grasp
  repair did not author USD.
- If packaging is skipped, collect package name, version, license, asset name,
  final thumbnail, and final USD path, then run `assemble-package-source`
  before `nv-core-package-sample`.
