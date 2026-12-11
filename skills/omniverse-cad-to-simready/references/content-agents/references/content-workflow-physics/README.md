# Agentic Physics Assignment

Upstream source of truth: https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/agentic/.agents/skills/content-workflow-physics/SKILL.md

Read [the shared agentic contract](../../agentic.md) for checkout resolution,
setup, inputs, evidence and failure handling. This is a documentation handoff,
not a local service wrapper.

Read the upstream Physics skill before execution. It owns component and mobility
decisions, topology handling, property inference, authoring, simulation-backed
validation and bounded refinement. Do not copy its implementation here.

```bash
(
  cd "$CONTENT_AGENTS_UPSTREAM_ROOT"
  . .venv/bin/activate
  content-workflow-cli preflight physics-runtime --no-install-missing \
    --repo-root "$CONTENT_AGENTS_UPSTREAM_ROOT" \
    --report /absolute/output/pipeline/assignment/physics-preflight.json
)
```

This only checks; without `--no-install-missing` the upstream command installs
missing components. Rerun with `--install-missing` only after the user explicitly
approves the install. Inspect the preflight report and stop if blocked, then run separately:

```bash
(
  cd "$CONTENT_AGENTS_UPSTREAM_ROOT"
  . .venv/bin/activate
  content-workflow-cli physics apply \
    --usd /absolute/path/to/accepted-material.usd \
    --output-dir /absolute/output/pipeline/assignment/physics \
    --output-usd /absolute/output/pipeline/assignment/physics/physics.usd \
    --runner codex --prompt-mode skill-routed --optimizer-selection agent \
    --visual-validation-max-iterations 3
)
```

For a single-mesh prop with cavities or openings (cups, mugs, containers,
handles), add `--collision-approximation convexDecomposition`: one convex hull
bridges the cavity and the handle. On the coffee-mug fixture, both settled and
passed review, convex decomposition in 0.23 s versus 0.43 s for the hull. Record
the chosen approximation in the stage report.

Select the user's configured runner and forward any physics guidance/reference
files using the upstream options. Do not substitute `--direct-executor` or a
REST service on failure. After checking the native acceptance evidence, restore
the local stage environment and hand the accepted Physics USD to local
`simready-conform-profile`, followed by the existing local validation gates.
