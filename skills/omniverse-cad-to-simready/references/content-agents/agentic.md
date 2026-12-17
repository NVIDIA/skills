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
`--install` to prepare the checkout. If either entry point is missing, stop
and ask the operator to verify the pinned checkout and complete the
[Content Agents Quickstart](https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/.agents/skills/quickstart/SKILL.md)
in its separate environment on Linux or WSL2. Preflight never launches its
setup script. Rerun preflight with `--check-only` after setup.
A ready check exports `CONTENT_WORKFLOW_CLI` and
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
`bwrap: setting up uid map: Permission denied` or
`bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted`, record the failed smoke test and run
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
status `pass`, a `material_output_published` trace event, and
`visual_quality_assessment.json` status `pass`, or status `fixed` after a
successful refinement when the published USD's SHA-256 matches the publication
receipt. Physics: manifest status `pass`, passed
runtime simulation and a visual review with status `pass`. The native wrapper
enforces the render-set and binding contracts behind those verdicts; do not
re-derive render counts from upstream prose to override a native pass.
Report a difference in documented frame counts as a warning.

Before handing Material to Physics, compare matching angles in the verification
and turntable images. Check both against the published USD's effective material
and the requested appearance. If the subject is missing, the views disagree or
both contradict the bound material, stop before Physics even after a native
`pass` or `fixed`. Keep the native verdict and record the conflicting evidence
separately. Matching images alone cannot establish that the material is correct.

A zero exit code, `completed`, or `needs_review` alone is not a local pass.
Unresolved issues, a missing publication receipt, a published-USD digest
mismatch, or missing evidence still stop assignment as failed or blocked. Preserve partial outputs and the exact recovery advice; do not claim
resume support beyond the selected upstream command. Map accepted paths into
local `materialized_usd_path`, `physics_usd_path` and `textured_asset_path`.
Keep Texture output separate from the simulation path unless selected for
validation; populate `textured_usdz_path` only for an actual USDZ output.

Local FET repairs remain post-assignment. Do not import composed-workflow
canonicalization, flatten-for-physics, pre-Physics FET001 or bounds-derived grasp
repair. Report incompatible domain prerequisites instead of silently invoking
another workflow. Final SimReady pass is decided by the local validation gates.

## Runner selection, startup diagnosis, and release limitations

Before launching Material or Physics, record the effective runner (`codex` or
`claude`), effective executable path and version, authentication mode, provider
setting (environment variable name only, never raw tokens or keys), and explicit
model name. Keep every secret out of logs, command lines, and reports.

Distinguish five separate startup and acceptance states; never collapse them
into a single pass or error:

1. **Login / authentication failure:** not signed in, missing auth status, or
   invalid auth JSON.
2. **Model access denial:** signed in, but the selected account or CLI rejects
   the default or requested model (for example `model_not_found`).
3. **Sandbox denial:** host user-namespace or AppArmor denial (such as
   `bwrap: setting up uid map: Permission denied` or
   `bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted`).
4. **Child configuration incompatibility:** a direct CLI smoke probe passed,
   but the pinned v0.6.2 Material or Physics child launch rejects a runtime or
   bridge configuration setting for that executable.
5. **Actual stage acceptance:** native Material (`workflow_run_manifest.json`,
   `material_output_published`, VQA) and Physics (manifest, simulation, visual
   review) verdicts. Passing login or a direct smoke probe never establishes
   Material or Physics acceptance.

When any supported runner, model, sandbox, or child-configuration gate fails,
stop before assignment, report the exact failing gate and remediation, and use a
documented compatible release or explicitly selected supported runner when
available. Never silently fall back between runners, auth modes, or providers,
and never substitute a model or strip a provider prefix.

### Bundled Codex default and executable selection (v0.6.2)

Keep unmodified bundled-default qualification (the bundled v0.6.2 Codex CLI
with ChatGPT login, no `CONTENT_WORKFLOW_CODEX_EXECUTABLE` override, no
`--model` override, and no provider settings) strictly separate from both an
explicit `--model "$MODEL"` launch and an operator-selected executable override
(`CONTENT_WORKFLOW_CODEX_EXECUTABLE`). Do not assume an arbitrary newer Codex
executable is compatible with the pinned v0.6.2 child bridge: an incompatible
executable can pass a direct smoke probe and still be rejected when Material or
Physics launches its child process. If you explicitly configure
`CONTENT_WORKFLOW_CODEX_EXECUTABLE`, set it to an absolute executable path,
record its version, and pass `--runner codex --model "$MODEL"` explicitly.

In v0.6.2, `content-workflow-cli auth status` ignores
`CONTENT_WORKFLOW_CODEX_EXECUTABLE`: it probes the package-locked Codex with that
CLI's default model, which a ChatGPT login can reject with `model_not_found`.
Skip standalone `auth status` and its sandbox smoke option. The probe runs
with `--ignore-user-config` and can attempt to contact the default service
while an API-key login is active, even with a custom provider configured.
Choose the route before running any authentication command.

- For an explicitly selected and approved custom provider, follow the
  [isolated provider diagnostic](../recovery-0.3.md#1-prepare-isolated-access)
  directly. Use a fresh Codex home without login files, the approved provider
  endpoint and the same model for the direct probe, Material and Physics.
  Skip the ChatGPT commands below. Keep credentials in the provider-specific
  environment variable. Never run standalone auth status in this route.
- For an API-key login in an existing home, stop before probing. Use the
  isolated route only if explicitly approved. If approval or isolation is
  unavailable, report assignment as blocked.

For the supported ChatGPT login only, use the direct probe below.
Run the direct workspace-write probe with the exact executable the launch will
use (`CONTENT_WORKFLOW_CODEX_EXECUTABLE` when explicitly set, otherwise the
package-locked Codex) and the explicit model (`MODEL`), then pass that same
`--runner codex --model "$MODEL"` pair on both `materials assign` and
`physics apply` (or on `physics apply` alone on a Physics-only path with no
preceding Material stage) so the launch cannot probe one model and execute the
bundled default:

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
probe blocks the stage; record the executable, its version, the model, and the
sanitized probe output. Passing the direct probe is a prerequisite only; the
actual Material and Physics child launches and their native evidence remain the
final verdict.

### Documented Claude Code CLI alternative (v0.6.2)

When the operator explicitly selects Claude Code on Linux or WSL2, use existing
Claude CLI authentication rather than Codex auth helpers:

1. Verify the selected Claude CLI with `claude auth status` (for example
   `claude auth status --json`, requiring exit code 0 and `"loggedIn": true`),
   along with Node.js/npm and sandbox prerequisites. Missing CLI, failed login,
   or invalid auth JSON blocks assignment.
2. Replace the entire `--runner codex --model "$MODEL"` pair on **both**
   `materials assign` and `physics apply` (or on `physics apply` alone when
   running a Physics-only path with no preceding Material stage) with
   `--runner claude --claude-execution-mode cli --model "$CLAUDE_MODEL"`,
   using the operator's compatible model and preserving all other stage
   arguments.
3. Keep Claude SDK (`--claude-execution-mode sdk`) strictly separate: it
   requires explicit SDK credentials; CLI login alone does not qualify SDK mode.
4. Do not fall back automatically between Codex and Claude or between CLI and
   SDK modes, and do not report a Claude run as resolving bundled Codex default
   sign-in. Report each runner and mode under its own qualification.

### Provider-key Codex route (unsupported on v0.6.2)

In v0.6.2, Codex auth and sandbox probes do not reliably exercise an API-key
provider with the launch's model and executable. A ChatGPT-authenticated probe
is not proof that an API-key or custom-provider launch is ready. Although the
`--codex-responses-url` and `--codex-api-key-env` flags (on `materials assign`)
and `--codex-config-json` (on `physics apply`) exist in the v0.6.2 CLI, the
provider-key Codex route is **not supported or qualified** for this release
baseline (matching `upstream-versions.lock.json`). Do not pass provider-key
flags in supported customer runs, do not fall back to a different provider, and
do not imply that an alternate-provider test resolves bundled Codex default
sign-in. Report this release limitation when provider-key authentication is
requested. The [manual diagnostic](../recovery-0.3.md) is for an operator
who explicitly chooses to investigate a separate provider. Do not use it
as a fallback or treat the diagnostic as a supported workflow.

A reported v0.6.2 remote OVRTX limitation can classify orbit frames as verification
views and fail Material post-apply VQA despite 24 rendered frames. The Material
reference's render-layout instructions avoid it up front. Preserve the
failure and artifacts; do not relabel frames or skip VQA automatically. A user-
requested VQA opt-out is unverified visual output, not a visual-review pass.
