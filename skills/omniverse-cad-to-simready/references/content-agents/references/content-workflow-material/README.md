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
    --respect-existing-material-bindings \
    --output-dir /absolute/output/pipeline/assignment/material \
    --output-usd /absolute/output/pipeline/assignment/material/material.usd \
    --additional-instructions-file /absolute/output/pipeline/assignment/material-render-instructions.md \
    --runner codex --model "$MODEL" --prompt-mode skill-routed --optimizer-selection agent \
    --vqa-refinement-max-iterations 3
)
```

For Codex with an explicitly probed model, keep `--runner codex --model "$MODEL"`
matched to the direct probe in `agentic.md` so the launch uses the same model
that was probed (keep unmodified bundled-default qualification, without
`--model` or `CONTENT_WORKFLOW_CODEX_EXECUTABLE`, strictly separate, and keep
the bundled executable separate from any operator-selected override). When the
operator selects Claude Code CLI, replace the entire
`--runner codex --model "$MODEL"` pair with
`--runner claude --claude-execution-mode cli --model "$CLAUDE_MODEL"` using the
operator's compatible model and verify authentication with `claude auth status`
(Claude SDK is a separate mode requiring SDK credentials). Do not pass
unsupported v0.6.2 provider-key flags (`--codex-responses-url` /
`--codex-api-key-env`) or fall back between runners or providers; stop before
assignment on any readiness or child-configuration failure (see `agentic.md`).
Forward provided references/context using the options in `agentic.md`; do not
silently substitute the user's model. The palette path is required, not a
placeholder to leave in an actual command. After checking the native acceptance
evidence, hand the accepted durable USD to the Physics reference. Do not run
local FET repairs between Material and Physics.

For CAD inputs without photos, create `asset-context.txt` from the user brief and
known asset context, explicitly stating that no reference photos were supplied.
Do not invent visual observations. Pass that text via `--reference`; when photos
exist, use `--reference-image` instead or alongside it. Create the output directory
before launch.

## Preserve the source look

Use the preservation flag above for ordinary conversion and assignment. In the
additional instructions, tell Material which surfaces already have bindings and
ask it to assign only unbound surfaces. For an explicit replacement, name the
requested surfaces and the new look. Keep all other surfaces protected. Only
omit the preservation flag when the user requests a whole-asset material reset.

Before launch, record the effective bound material and connected appearance
textures on each protected mesh or material subset, plus the source base color
and roughness when those define the finish. Reopen the published
Material USD and check the corresponding surfaces. Their bound surface shaders
must still use the source textures (repackaged paths are fine if they resolve
to the same images). Compare the source and output color, finish and markings
under matching lighting. A matte red finish must stay matte red.
If a protected surface loses a texture or changes its finish, stop before
Physics and keep the input USD. A passing native VQA or a PNG path elsewhere in
the file is insufficient to accept that output.

## v0.6.2 render-set and readiness workarounds

v0.6.2's post-apply review needs exactly 24 turntable frames. It counts a final
render as a turntable frame only when it captured both the 4-view and the
24-view orbit, or when the frame's path contains `turntable`. A child that
renders only the orbit into another folder fails with "Post-apply VQA requires
exactly 24 turntable frames" even though 24 frames exist (a known v0.6.2
limitation). Before launch, write this file outside the
run directory and pass it with `--additional-instructions-file`:

```markdown
Preserve existing bound looks and their connected textures. Assign unbound
surfaces only, except for replacements the user explicitly requested.

When preserving a binding, record `prim_paths` and a nonempty `rationale`
in `reviewed_no_override`. Omit replacement `material_name` and `material_path`
from that decision group. Record the existing material and maps in the binding
audit. Leave generation of `assignments.json` to the native finalizer.

Final renders (required layout for this workflow):
- Render the four verification views as one `--orbit 4` job with
  `--output <run_dir>/final_renders/verification/view.png`.
- Render the 24-frame turntable as a separate `--orbit 24` job with
  `--output <run_dir>/final_renders/turntable/turntable.png`.
- Use `--res 768x768` or smaller for both.
```

Replace `<run_dir>` with the absolute `--output-dir`.

Check that the subject is visible in both orbits even if visual review passes.
An orbit under a scaled or rotated parent can miss the subject. Saving after
the orbit can also overwrite the original camera pose. Keep failed evidence.
For assets with transformed camera parents, include these instructions in a
fresh run. Choose an unused root camera name.

> Use the package-provided `usd-cli-tel` command. Save, reopen and audit the
> flattened USD before both render jobs. In the reopened session only, run
> `usd-cli-tel create camera ReviewFrame --parent /` and then
> `usd-cli-tel camera use /ReviewFrame`. Use this temporary camera for both
> orbits. Do not save the review session over the asset.

Compare the published camera transforms with the source. Stop before Physics
if a camera changed, the subject is missing or the views disagree at the
same angle.

Run `usd-cli render-probe --require-engine ovrtx` again right before the launch
so the remote renderer is warm. If `materials assign` exits 2 with
`ovrtx_preflight_failed` and an HTTP 502/503/504 before any child launch,
relaunch once into a fresh output directory, with the instructions file updated
to that directory: v0.6.2's readiness render does not retry a transient remote
gateway error, and it has authored nothing yet. Any other failure, or a second
504, stops the stage.
