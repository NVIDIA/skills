# Agentic Texture Authoring

Upstream source of truth:
https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/agentic/.agents/skills/content-workflow-texture/SKILL.md

Read [the shared setup and handoff contract](../../agentic.md), then the upstream
skill and its `references/capability-matrix.md`. Run only when texture generation
is requested. The outer agent chooses focused operations; do not call a Texture
service or `texture run --execution-mode fixed`.

1. Freeze the source/dependency identity, selected material/prim scope, reference
   roles, output directory, preservation requirements and stop policy.
2. Follow upstream `content-texture-scope` for UV readiness and `texture prepare`.
   Respect the supported UV leaf modes and source-format restrictions; do not
   recreate projection/atlas preparation locally.
3. Author the upstream outer capability plan. Select exactly one candidate path:
   `texture apply-provided` with actual outer-generated images, or `texture
   generate` with an explicitly configured supported generator. Never reinterpret
   reference images as candidates. Leave service-backed proposal/critique leaves
   unselected; the outer agent performs semantic decisions.
4. Use `content-texture-quality` / `texture evidence` to capture matched source
   and candidate OVRTX views. Directly inspect them and the references, then
   record per-unit accept/reject/revise through `texture review`.
5. Only after all required units are accepted, use `content-texture-publish` /
   `texture publish`. Preserve publication validation, exact dependency closure
   and the final receipt; use its actual published path.

Read each focused command's `--help` and upstream input schema. Do not invent
packet fields, select graph workflows just to run this step, or duplicate the
upstream validators. If image generation or visual inspection is unavailable,
report a blocked requested Texture stage, not a service fallback.

Record unselected proposal/critique as `not_requested`, never pass. Keep the
Texture asset distinct from the Physics simulation asset. If the user selects
the textured asset as final simulation output, run local conformance and all
validation gates on that exact published asset before final rendering/packaging.
