# CAD to SimReady Troubleshooting

| Symptom | Action |
|---|---|
| Local manifest/runtime missing | Rerun the selected local preflight target and source its env; do not disable enforcement. |
| Content Agents checkout or CLI missing | Follow `content-agents/agentic.md` and the locked upstream setup; no container fallback. |
| Tooling ready but runner/render/simulation fails | Treat the selected upstream domain readiness as blocked; tooling readiness is narrower. |
| Material or Physics acceptance unresolved | Preserve native evidence and partial outputs; use upstream recovery or a fresh stage directory. |
| Texture generation or visual review unavailable | Block the requested Texture stage; do not substitute a service or reuse references as candidates. |
| Final render is blank/wrong/missing | Rerun `render-usd` after inspecting usd-cli readiness, framing and final USD identity. |
| `GSP.001` | Route through local `simready-conform-profile` to upstream Foundation FET005; require inspected visual evidence or explicit points, never a bounds-only placeholder. |
| `RB.MB.001` | Count actual `UsdPhysics.RigidBodyAPI` prims. Promote reusable component colliders/part roots through upstream FET004 when applicable; never invent geometry. |

Upstream FET sources:
https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-005-standard/SKILL.md
https://github.com/NVIDIA/simready-foundation/blob/v2026.08.0/skills/simready-foundation-conform-fet-004-standard/SKILL.md

For single-mesh or single-GeomSubset assets the existing `simready-validate`
single-component policy preserves `RB.MB.001` under `ignored_issues`. Keep every
repair report and validate the newest authored USD. Local FET repairs remain
after assignment; do not import upstream composed-workflow early repairs.
