# Content Agents

## When to Use

Use this documentation router for upstream v0.6 agentic Material, Physics and
optional Texture authoring. Run the selected domain skills one at a time and
hand off only their accepted durable outputs. No REST clients, service containers,
or local monolithic runner are part of this route.

Upstream: https://github.com/nvidia-omniverse/content-agents/tree/v0.6.2

## Prerequisites

Read [agentic.md](agentic.md) for the locked checkout, tooling preflight,
runner/render/simulation readiness, input and native acceptance contracts.
Local preflight prepares tooling only; domain checks remain mandatory.

## Routing

| Request | Reference |
|---|---|
| Material assignment | [content-workflow-material](references/content-workflow-material/README.md) |
| Physics assignment | [content-workflow-physics](references/content-workflow-physics/README.md) |
| Requested texture generation | [content-workflow-texture](references/content-workflow-texture/README.md) |
| Final render or thumbnail | [render-usd](../render-usd/README.md), using upstream usd-cli |

For end-to-end assignment use Material then Physics. Texture runs only when
requested. Do not invoke upstream `cad-to-simready run`, `asset run`, `scene run`,
fixed-pipeline services or container deployment as a fallback.

## Inputs

Resolve the minimum-valid USD, output root, selected runner, material library,
optional reference images/documents, context guidance and explicit Texture scope.
Record `property_assignment_mode=agentic`. Keep source assets immutable.

## Instructions

1. Complete tooling and selected domain readiness checks.
2. Do not run `simready-conform-profile`, FET001 unit normalization, or other FET
   repairs before the first Content Agents call. Record repairable findings for
   local post-assignment conformance. Domain-owned derivative authoring remains
   the selected upstream skill's responsibility.
3. Run Material; require binding coverage and accepted visual-quality evidence.
4. Follow the [textured Material handoff](references/content-workflow-physics/README.md#textured-material-handoff)
   before Physics. Require accepted authored-output,
   behavior and simulation evidence. Let the upstream skill own optimizer policy.
5. For requested Texture, select focused upstream operations, review candidate
   evidence and require a publication receipt. Keep the published asset separate
   from the simulation path unless the user selects it for validation.
6. Pass the accepted simulation USD to local `simready-conform-profile`, then
   the existing local validation, final rendering and optional packaging stages.

## Command Patterns

Use the nested reference patterns one stage at a time. Texture's focused commands
are selected by the outer agent; no local copy of their controller is needed.

## Output Format

Record assignment mode, upstream ref/commit, runner, input USD, run directory,
accepted output path, native status, evidence paths, local status and next step.
Preserve native evidence and normalize paths into the local workflow report.
Do not fabricate service sessions or treat an existing USD as accepted evidence.

## Limitations

Only selected Content Agents capabilities are delegated. Conversion, FET repairs,
profile validation and packaging remain local stage references.

## Troubleshooting

If upstream tooling, authentication, renderer, palette or simulation/generator
readiness fails, preserve its blocker and remediation. Do not start services to
work around it. Keep previous artifacts and use a fresh run unless upstream
explicitly supports resume for that operation.

## Pass/Fail Policy

Apply [agentic.md](agentic.md)'s native evidence checks before every handoff.
Stop on failed or unresolved assignment. Later local validation findings follow
`needs_rerun`; upstream completion does not establish SimReady pass.

## Next Steps

Run local conformance and validation on the accepted simulation USD. Use
`render-usd` on the final reported asset, then package only the clean deliverable.
