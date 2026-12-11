# Agentic Content Agents Setup and Handoff

## Upstream source of truth

Use https://github.com/nvidia-omniverse/content-agents with the release baseline in
`../../upstream-versions.lock.json`: v0.6.2; stable patches `>=0.6.2,<0.7`
are accepted. Read the selected upstream skill
through its root discovery tree:

- Material: https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/agentic/.agents/skills/content-workflow-material/SKILL.md
- Physics: https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/agentic/.agents/skills/content-workflow-physics/SKILL.md
- Texture: https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/agentic/.agents/skills/content-workflow-texture/SKILL.md
- Rendering: https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/agentic/.agents/skills/usd-cli/SKILL.md
- Setup: https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/.agents/skills/quickstart/SKILL.md

The root paths are `.agents/skills/<name>/SKILL.md`; follow their focused
references. Keep conversion, research, FET conformance, validation gates,
packaging and overall acceptance in this local workflow. Do not run upstream
`cad-to-simready run`, `asset run` or `scene run`.

## Checkout and tooling readiness

Local preflight's `content-agents` target prepares the pinned checkout and
upstream tooling. Resolve `CONTENT_AGENTS_UPSTREAM_ROOT`, otherwise
`${PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT:-$HOME/.physical-ai-skill-hub/upstreams}/content-agents`.
Do not scan workspaces or silently change a user-owned mismatched checkout.
Use authenticated Git access if browser access is unavailable.

Preflight checks the existing checkout and verifies `content-workflow-cli` and
`usd-cli`. If tooling is missing, report it. With operator approval, rerun with
`--install` to prepare the checkout and run upstream setup. A ready check exports `CONTENT_WORKFLOW_CLI` and
`USD_CLI` without replacing the local converter/validator environment.
`--skip-content-agents` is only for requests needing no Content Agents capability;
render-only or requested Texture still need this tooling target.

The manifest's `content_agents.readiness_scope=tooling-only` is not domain
execution readiness. Before assignment, complete the selected upstream skill's
runner authentication, renderer, material library, simulation or generator gates.
Before each domain launch, confirm in order: the runner authentication probe
(see Codex selection below),
`usd-cli render-probe --require-engine ovrtx` when rendering, the material
library path, and the Physics runtime report or selected Texture generator.
Missing readiness blocks that stage; never fall back to REST services or deploy
containers. The lock's `content_agents_qualification` records the v0.6.2
runtime qualification: one asset, with the Codex ChatGPT login. Report any
other runner, route or asset class as its own qualification.

## Native Ubuntu 24.04 sandbox readiness

On Ubuntu 24.04, AppArmor can block bubblewrap's user namespaces even when
`kernel.unprivileged_userns_clone=1`. If the Codex sandbox fails with
`bwrap: setting up uid map: Permission denied`, record the failed smoke test and run
`sysctl kernel.apparmor_restrict_unprivileged_userns kernel.unprivileged_userns_clone`.
If both values are 1, report the stage as blocked and ask the host owner for an
approved policy or a provisioned host. Keep the host security settings in place.
Rerun the workspace-write smoke test with the selected Codex executable and model
before starting Material.

## Domain execution readiness

Use native Linux or WSL2, Python 3.12 and uv. Material/Physics child runners
require Node.js/npm and the selected Codex/Claude authentication. Inherit the
user's model unless explicitly overridden. Follow the pinned quickstart's
runner-specific checks and command `--help` before launch; do not require a
NVIDIA deployment key merely because property assignment was requested.

Follow upstream `usd-cli` for local OVRTX provisioning or an explicitly configured
remote backend, and verify `usd-cli render-probe --require-engine ovrtx`.
WSL2 requires remote OVRTX. Backend placement is owned by usd-cli; this workflow
never manages Docker/Compose services or generic REST health probes. Do not
start a competing sidecar or override a workflow-owned render session.

When Physics is requested, check its runtime before starting assignment. The
upstream command installs missing components unless given `--no-install-missing`:

```bash
(
  cd "$CONTENT_AGENTS_UPSTREAM_ROOT"
  . .venv/bin/activate
  content-workflow-cli preflight physics-runtime --no-install-missing \
    --report /absolute/output/physics-runtime.json
)
```

If components are missing, show the report's install commands and rerun with
`--install-missing` only after the user explicitly approves. Retain the report and stop
before assignment if the runtime probe fails. Texture requires a frozen scope and either an explicitly
selected generator or outer-generated candidate images, followed by direct
visual review. It does not require a Texture Agent service.

Use the upstream checkout's own `.venv` in a subshell. Resolve paths absolutely
before changing directories. Restore the local preflight environment before
local conformance/validation; do not replace its Python or Foundation root.
Do not print, copy into reports, or pass secrets on command lines.

## Inputs and acceptance

Material needs a real `materials.yaml` and matching library. Use the selected
library or explicitly report the shipped default at
`apps/material_agent/data/materials/material_libs_default/materials.yaml`.
Forward context with `--additional-instructions-file`, and supplied evidence
with `--reference`/`--reference-image`. Preserve uncertainty in research.

Use explicit durable `--output-usd` paths in fresh per-stage run directories.
Read each skill's native output contract and retain its evidence unchanged:

- Material: assignments, visual-quality assessment, validation evidence,
  binding audit, application/review receipts, trace and renders. Require complete
  binding coverage and accepted visual review.
- Physics: assignments, behavior assessment, validation evidence and simulation/
  render artifacts tied to the accepted durable USD.
- Texture: preparation, outer plan, candidate generation, matched evidence,
  per-unit outer review, publication validation and publication receipt.
  Only the accepted published asset can be handed off.
- Final rendering: exact final USD identity, native render response, actual PNG
  path and direct inspection. Domain evidence images are not final renders of
  a later conformed USD.

While `materials assign` or `physics apply` runs (often 5–10 minutes), wait for
the launch command to return; it exits when the stage ends. Every check while
it runs is a model call that re-sends the whole context. If you must check, use
`sleep 240` (or longer) before each look, and read only the last lines of its log.

Accept a domain stage on its native verdicts. Material: `workflow_run_manifest.json`
status `pass`, `visual_quality_assessment.json` status `pass` and a
`material_output_published` trace event. Physics: manifest status `pass`, passed
runtime simulation and a visual review with status `pass`. The native wrapper
enforces the render-set and binding contracts behind those verdicts; do not
re-derive render counts from upstream prose to override a native pass, and report
a discrepancy you notice as a warning.

A zero exit code, `completed`, or `needs_review` alone is not a local pass.
Unresolved authoring/review or missing evidence stops assignment as failed or
blocked. Preserve partial outputs and the exact recovery advice; do not claim
resume support beyond the selected upstream command. Map accepted paths into
local `materialized_usd_path`, `physics_usd_path` and `textured_asset_path`.
Keep Texture output separate from the simulation path unless selected for
validation; populate `textured_usdz_path` only for an actual USDZ output.

Local FET repairs remain post-assignment. Do not import composed-workflow
canonicalization, flatten-for-physics, pre-Physics FET001 or bounds-derived grasp
repair. Report incompatible domain prerequisites instead of silently invoking
another workflow. Final SimReady pass is decided by the local validation gates.

## Codex selection and release limitations

To use the operator-selected Codex rather than the upstream package-locked CLI,
set `CONTENT_WORKFLOW_CODEX_EXECUTABLE` to its absolute executable path before
launches. Record its version and pass the chosen model explicitly with `--model`;
a provider-qualified model name must match the configured provider. Do not
silently strip its prefix or substitute a model.

In v0.6.2, `content-workflow-cli auth status` ignores
`CONTENT_WORKFLOW_CODEX_EXECUTABLE`: it probes the package-locked Codex with that
CLI's default model, which a ChatGPT login can reject with `model_not_found` even
when the launch would run. Do not treat that failure as the runner verdict. The
runner authentication probe uses the executable the launch will use
(`CONTENT_WORKFLOW_CODEX_EXECUTABLE` when set, otherwise the package-locked Codex)
and the chosen model. Set `CODEX` to that executable and `MODEL` to the model:

```bash
"$CODEX" login status &&
probe="$(mktemp -d)" &&
"$CODEX" exec --ephemeral --skip-git-repo-check --sandbox workspace-write \
  --model "$MODEL" --cd "$probe" \
  "Run exactly this shell command using the command tool: printf ok > .codex-smoke. Then reply exactly OK." \
  </dev/null &&
test "$(cat "$probe/.codex-smoke")" = ok
```

Close stdin as shown; `codex exec` otherwise waits for more input. A failing
probe blocks the stage; record the executable, its version, the model and the
probe output. The launch's own result remains the final verdict. Under a
ChatGPT login the package-locked Codex is rejected for current models, so set
`CONTENT_WORKFLOW_CODEX_EXECUTABLE` to a current Codex.

In v0.6.2, Codex auth/sandbox probes do not reliably exercise an API-key provider
with the launch's model and executable. A ChatGPT-authenticated probe is not
proof that an NVIDIA/custom-provider launch is ready. Provider-aware `--codex-responses-url` / `--codex-api-key-env` flags
are not part of this pin; do not pass them to v0.6.2 or fall back to a different provider. Report
this readiness limitation when that authentication mode is requested.

A reported v0.6.2 remote OVRTX limitation can classify orbit frames as verification
views and fail Material post-apply VQA despite 24 rendered frames. The Material
reference's render-layout instructions avoid it up front. Preserve the
failure and artifacts; do not relabel frames or skip VQA automatically. A user-
requested VQA opt-out is unverified visual output, not a visual-review pass.
