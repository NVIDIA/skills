# Agentic Material Assignment

Upstream source of truth: https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/agentic/.agents/skills/content-workflow-material/SKILL.md

Read [the shared agentic contract](../../agentic.md) for checkout resolution,
setup, inputs, evidence and failure handling. This is a documentation handoff,
not a local service wrapper.

Read the upstream Material skill and its output-artifacts reference before
execution. It owns material selection, optimizer decisions, binding, visual
review and bounded refinement. Do not copy its implementation here.

```bash
(
  cd "$CONTENT_AGENTS_UPSTREAM_ROOT"
  . .venv/bin/activate
  mkdir -p /absolute/output/pipeline/assignment/material
  content-workflow-cli materials assign \
    --usd /absolute/path/to/minimum-valid.usd \
    --reference /absolute/path/to/asset-context.txt \
    --materials-yaml /absolute/path/to/materials.yaml \
    --output-dir /absolute/output/pipeline/assignment/material \
    --output-usd /absolute/output/pipeline/assignment/material/material.usd \
    --additional-instructions-file /absolute/output/pipeline/assignment/material-render-instructions.md \
    --runner codex --prompt-mode skill-routed --optimizer-selection agent \
    --vqa-refinement-max-iterations 3
)
```

Select `--runner claude` when that is the user's configured runner. Forward
provided references/context using the options in `agentic.md`; do not override
the user's model. The palette path is required, not a placeholder to leave in
an actual command. After checking the native acceptance evidence, hand the
accepted durable USD to the Physics reference. Do not run local FET repairs
between Material and Physics.

For CAD inputs without photos, create `asset-context.txt` from the user brief and
known asset context, explicitly stating that no reference photos were supplied.
Do not invent visual observations. Pass that text via `--reference`; when photos
exist, use `--reference-image` instead or alongside it. Create the output directory
before launch.

## v0.6.2 render-set and readiness workarounds

v0.6.2's post-apply review needs exactly 24 turntable frames. It counts a final
render as a turntable frame only when it captured both the 4-view and the
24-view orbit, or when the frame's path contains `turntable`. A child that
renders only the orbit into another folder fails with "Post-apply VQA requires
exactly 24 turntable frames" even though 24 frames exist (a known v0.6.2
limitation). Before launch, write this file outside the
run directory and pass it with `--additional-instructions-file`:

```markdown
Final renders (required layout for this workflow):
- Render the four verification views as one `--orbit 4` job with
  `--output <run_dir>/final_renders/verification/view.png`.
- Render the 24-frame turntable as a separate `--orbit 24` job with
  `--output <run_dir>/final_renders/turntable/turntable.png`.
- Use `--res 768x768` or smaller for both.
```

Replace `<run_dir>` with the absolute `--output-dir`.

Run `usd-cli render-probe --require-engine ovrtx` again right before the launch
so the remote renderer is warm. If `materials assign` exits 2 with
`ovrtx_preflight_failed` and an HTTP 502/503/504 before any child launch,
relaunch once into a fresh output directory, with the instructions file updated
to that directory: v0.6.2's readiness render does not retry a transient remote
gateway error, and it has authored nothing yet. Any other failure, or a second
504, stops the stage.
