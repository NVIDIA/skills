---
name: omniverse-cad-to-simready
description: "Open this SKILL.md first for CAD-to-SimReady workflows and single-stage requests, including Physics-only requests to add physics to an existing USD while preserving its materials. Route conversion, material assignment, conformance, validation and packaging to the matching reference. Delegate Material, Physics and optional Texture to upstream v0.6 agentic skills. Native Windows supports conversion only. Do not select this skill for viewer-only requests such as building a browser or desktop RTX USD viewer for SimReady assets."
version: "0.3.0"
license: Apache-2.0
tools:
  - Read
  - Shell
allowed-tools: Read Write Bash WebFetch Env
permissions: [env, file_read, file_write, network, shell]
compatibility: >
  Documentation-driven orchestrator. Agentic Material/Physics/Texture use Content Agents
  v0.6.2 on Linux/WSL2 with Python 3.12, uv, an authenticated Codex or Claude
  runner, Node.js/npm, a material library and the upstream rendering/simulation
  prerequisites. Final rendering uses upstream usd-cli; no Content Agents
  service-container deployment is part of this workflow.
metadata:
  author: Omniverse
  version: "0.3.0"
  tags:
    - physical-ai
    - simready
    - workflow
    - cad
    - conversion
  domain: ai-ml
  languages:
    - python
---

# CAD to SimReady

## When to Use

Coordinate conversion, authoring, validation, conformance, rendering and packaging from a source asset to a SimReady asset or package.

This documentation-driven skill ships no `scripts/run.py` and needs no hub checkout.
`Shell` runs installed stage references; upstream dependencies may need pinned checkouts.

## When Not to Use

For requests outside the workflow and its individual stages, run
no preflight or conversion. Viewer-only examples include a browser or
desktop RTX USD viewer, even for already-SimReady assets (route to
`omniverse-realtime-viewer`); camera controls, object picking, a stage tree or
render-settings UI; USD browsing or authoring with no SimReady goal.

Upstream Content Agents: https://github.com/nvidia-omniverse/content-agents/tree/v0.6.2

## Prerequisites

- Python 3.12 and `uv` for the local stage references.
- Local `preflight` for conversion/validation dependencies and its exported
  `PHYSICAL_AI_PREFLIGHT_MANIFEST` with `PHYSICAL_AI_REQUIRE_PREFLIGHT=1`.
- Local conversion/validation needs no OAuth token or API key; CAD 0.4 adds no new credentials.
- Agentic Material/Physics/Texture assignment requires an authenticated Codex or Claude runner and
  the pinned Content Agents v0.6.2 setup in `references/content-agents/agentic.md`.
  The manifest certifies tooling only; upstream domain readiness gates remain required before execution.
- Resolve upstream clones under
  `${PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT:-$HOME/.physical-ai-skill-hub/upstreams}`
  with per-upstream overrides; do not scan broad developer workspaces.

## First Action

Check the host and requested scope before preflight or any other stage.
A request to convert an asset to SimReady requires the full workflow. On native Windows, proceed only for an explicit conversion-only request. For a broader request, stop before preflight and direct the user to Linux or WSL2.
For Windows conversion-only, set `property_assignment_intent=skip`, use only `convert-to-usd` with `usd-convert-cad` or `usd-convert-asset`, then return the USD and conversion report. Do not run validation, including `validate-usd-minimum`, assignment, conformance, rendering or packaging.
For Physics-only work on an existing USD, follow `references/workflow.md` and the Physics handoff. Skip conversion and Material.

For any broad CAD/source-asset to SimReady request on a supported host, assume
`property_assignment_intent=run` unless the user explicitly asks for
conversion-only, validation-only, or no material/physics assignment.
Use `property_assignment_mode=agentic`: delegate Material, Physics and requested
Texture to their upstream domain skills; final rendering uses upstream usd-cli.
Read `references/content-agents/README.md` and its mode-specific setup before
assignment. Do not invoke the upstream composed CAD-to-SimReady workflow.

Run local `preflight` for the selected local stages and `content-agents` tooling when assignment, Texture or
requested/profile-required rendering is needed. Preflight checks the existing environment by default.
Prepare the selected upstream runner, palette and renderer; check the Physics runtime with `--no-install-missing` and install it only after explicit user approval.
Use `--skip-content-agents` only when assignment, Texture and rendering are all out of scope.

If runner authentication or a domain readiness gate fails, stop assignment once
the pinned tools are prepared; mark Material, Physics and requested Texture
`blocked` with the readiness evidence and never report them as completed.
Context research and agentic assignment can send asset names, metadata or
renders to external search and LLM services; say so first, and skip both when
the user marks the source confidential or opts out.

Treat Gaussian splat requests as conversion-only unless SimReady is explicit and separate simulation geometry exists.
For conversion-only requests on Linux/WSL2, set `property_assignment_intent=skip`, run `convert-to-usd`, then `validate-usd-minimum`.
For validation-only requests, validate without conversion.

## Instructions

1. Confirm source path and output root. Apply only steps in scope, subject to the host limits above.
   In mixed folders, label USD matching a successful sibling conversion report's output path as prior conversion output.
   List other inputs separately and ask which to use before reuse or conversion.
2. Resolve property assignment intent and mode before selecting readiness work.
3. Run local preflight. If dependencies are missing, report them and ask before rerunning with `--install`. Source the env file once preflight is ready.
   It may use a provided `--source-asset`, `--source-format`, or `--conversion-tools` value to scope dependencies.
   `convert-to-usd` and the upstream converter references still decide actual conversion support.
   Keep upstream agentic and local converter/validator virtual environments separate.
4. Read `references/workflow.md` and `references/commands.md`. Prepare only the
   selected assignment mode; preserve its readiness reports and blockers.
5. Run `identify-asset-context` on the original source when web search is available or property assignment will run.
   Pass guidance as evidence to Material/Physics, preserving uncertainty.
6. Route through `convert-to-usd`, or use existing USD input directly.
7. Run `validate-usd-minimum` as the pre-assignment viability gate. Record
   repairable unit/profile findings, but do not run `simready-conform-profile`,
   FET001, or any other FET repair before Content Agents assignment when
   property assignment will run.
8. When both stages are requested, follow `content-agents` in order, Material then Physics, using the accepted
   durable USD from each skill. Preserve existing looks unless replacement is requested.
   Retain binding, visual, behavior and simulation evidence. Use the agentic Texture reference only
   when requested; retain its published asset separately from simulation USD.
9. Run local `simready-conform-profile` on the latest accepted simulation USD
   after assignment and preserve every selected FET repair report.
10. Run `omni-asset-validate`, `omni-asset-validate-geometry`,
    `omni-asset-validate-physics`, and `simready-validate` in order.
11. Repair through local `simready-conform-profile` and rerun all four gates on the newest authored USD.
    Allow at most two cycles per distinct requirement code (such as UN.007), counting it once per cycle across gates.
    Stop earlier if a cycle changes nothing or repeats a finding.
12. For requested renders, packages or profile-required `SR.002`, run `render-usd`
    (upstream usd-cli) on the final conformed USD: (1) run `usd-cli
    render-probe --require-engine ovrtx`; if OVRTX is unavailable, stop and
    report the render `blocked` (OVRTX unavailable), as a local preview is never
    final evidence; (2) render and wait for completion; (3) confirm a non-empty
    PNG; (4) open and inspect it; (5) hand it to `assemble-package-source` as the
    thumbnail. Domain evidence images do not replace this render.
13. For packages or profile-required layout/thumbnail artifacts, run
    `assemble-package-source` to create `deliverable/<asset>/simready_usd/`.
    Rerun all four gates on `root_usd_path` with the same profile/version
    after required artifacts exist. Package only the report's `deliverable_root`
    with the two `nv-core-package-sample*` references. Record `--thumbnail-review visible`
    only after inspecting every subject. Otherwise stop. Keep reports under `pipeline/`.
    Never pass `--overwrite` while an input lives inside the existing `deliverable/`.
14. Confirm in order: pinned tools prepared; conversion accepted; assignment
    accepted or `blocked` with evidence; conformance and the four validation
    gates run on the newest USD. Then emit the consolidated report with assignment
    mode, upstream revision, native evidence, accepted paths, findings and next work.

## Output Format

Emit consolidated Markdown and JSON reports on every run, including blocked runs. Report overall status as `passed`,
`blocked`, `failed`, or `needs_rerun`. See `references/workflow.md` for the
required Markdown and JSON report fields. Every run, including a blocked one,
ends with the final USD path (or `none` and the reason), a per-stage status
table, the overall status and the report JSON path. Agentic assignment needs no
REST endpoint or deployment key; their absence is not a blocker.

## Detailed References

Read only the references needed for the current request:

- `references/content-agents/README.md`: agentic Material/Physics/Texture contracts.
- `references/identify-asset-context/README.md`: asset context research.
- `references/preflight/README.md`: local setup, manifest/env and tooling checks.
- `references/workflow.md`: inputs, routing, validation policy and report fields.
- `references/commands.md`: concrete portable script command patterns.
- `references/assemble-package-source/README.md`: package source and deliverable checks.
- `references/troubleshooting.md`: symptom/cause/fix table and FET repair routing.
- `references/publishing-layout.md`: frontmatter notes and file-tree rationale.

## Publishing Layout Notes

`skills/omniverse-cad-to-simready/` is the source of truth. The `.agents/skills` symlink is a compatibility alias and the nested `references/` tree is intentional. See `references/publishing-layout.md`.

## Limitations

- Coordinates existing stages; no monolithic runner.

## Troubleshooting

Read `references/troubleshooting.md` only when a stage or validation gate fails.

## Hard Rules

- Keep this workflow documentation-driven. Use stage-specific installed
  references; do not add or call a single `omniverse-cad-to-simready` runner.
  Do not delegate to upstream `cad-to-simready run`, `asset run` or `scene run`.
- Delegate conversion to local `convert-to-usd`; do not substitute a converter.
- Delegate Material, Physics and requested Texture to v0.6 domain skills.
  Use upstream usd-cli for rendering; do not deploy service containers.
  Keep local conversion, context, conformance, validation, rendering, packaging
  and final status policy. Never silently switch assignment modes.
- Local tools resolve from the preflight manifest first, then from `PATH`; the MuJoCo and URDF converters
  resolve from `PATH` only. Do not bypass required manifest checks. Agentic readiness is separate; a
  tooling-ready entry does not mean authentication/render/simulation is ready.
- Use the locked v0.6 checkout for every Content Agents dependency; never
  fall back to fixed-pipeline services or container deployment.
- Local FET repairs and SimReady profile validation are post-assignment work.
  Do not copy upstream composed-workflow pre-Material canonicalization,
  pre-Physics unit repair, or flatten-for-physics into this workflow.
- Stop at the first failing setup, conversion, property-assignment, or
  conformance authoring gate. Best effort requires an explicit user request,
  recorded as `best_effort_requested`: run only independent diagnostics on
  the last accepted USD; dependent stages stay blocked. Never waive readiness
  or acceptance. Validation findings (steps 10-11) continue diagnostics and
  yield `needs_rerun`. With no meaningful USD, stop and report the blocker.
- Route `GSP.001` to upstream Foundation FET005 via the local conformance
  reference. Require visual evidence or explicit grasp points; do not create a
  bounds-only placeholder. Report blocked repair with its missing-input reason.
- Preserve every stage report and pass the concrete accepted output USD path
  into the next stage. An upstream `completed` status alone is not SimReady pass.
