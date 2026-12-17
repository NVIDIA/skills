# Agentic Physics Assignment

Upstream source of truth: https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/agentic/.agents/skills/content-workflow-physics/SKILL.md

Read [the shared agentic contract](../../agentic.md) for checkout resolution,
setup, inputs, evidence and failure handling. This is a documentation handoff,
not a local service wrapper.

## Textured Material handoff

Before Physics, check the accepted USD for absolute texture paths or references
outside its input folder. A texture can resolve locally and still be missing
from the staged Physics input. If all dependencies are relative and contained,
use the accepted publication directly. Otherwise keep the original USD, its
receipt and its run directory unchanged.

1. Stage a copy and its approved textures in a fresh directory. Preserve
   distinct files and tile sets. Stop on missing dependencies, name collisions
   or uncertain ownership.
2. Change only texture paths in the copy. Make each relative to its authoring
   layer. Reopen the copy and verify that every dependency stays inside the
   new directory.
3. Compare texture digests, connected shader inputs, dimensions and transforms
   with the original. Repeat minimum validation and compare matched OVRTX
   views. Stop on any unexplained difference.
4. Record both USD digests. Pass the verified copy to `--usd` and check its
   digest against the Physics manifest's source digest.

## Physics execution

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
    --runner codex --model "$MODEL" --prompt-mode skill-routed --optimizer-selection agent \
    --visual-validation-max-iterations 3
)
```

For a single-mesh prop with cavities or openings (cups, mugs, containers,
handles), add `--collision-approximation convexDecomposition`: one convex hull
bridges the cavity and the handle. On the coffee-mug fixture, both settled and
passed review, convex decomposition in 0.23 s versus 0.43 s for the hull. Record
the chosen approximation in the stage report.

When Material precedes Physics, use the verified handoff described above and
keep the same configured runner and explicit compatible model used for Material;
on a Physics-only path with no preceding Material stage, pass the stage input
USD (for example `minimum-valid.usd`) to `--usd` and complete the runner
readiness check in `agentic.md` directly. For Codex with an explicitly probed
model, keep `--runner codex --model "$MODEL"` matched to the direct probe in
`agentic.md` (keep unmodified bundled-default qualification, without `--model`
or `CONTENT_WORKFLOW_CODEX_EXECUTABLE`, strictly separate). When using Claude
Code CLI, replace the entire `--runner codex --model "$MODEL"` pair with
`--runner claude --claude-execution-mode cli --model "$CLAUDE_MODEL"` (preserving
all stage arguments and verifying authentication with `claude auth status`;
Claude SDK is a separate mode requiring SDK credentials). Do not pass
unsupported v0.6.2 provider-key configuration (`--codex-config-json`), do not
silently fall back between runners or providers, and do not substitute
`--direct-executor` or a REST service on failure; stop if readiness, child
configuration, or native acceptance fails (see `agentic.md`). Forward any
physics guidance/reference files using the upstream options. After checking the
native acceptance evidence, restore the local stage environment and hand the
accepted Physics USD to local `simready-conform-profile`, followed by the
existing local validation gates.
