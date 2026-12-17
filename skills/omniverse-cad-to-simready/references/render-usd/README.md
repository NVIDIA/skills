# Render Final USD with usd-cli

## When to Use

Use for requested previews, thumbnails and final renders of the latest locally
conformed USD. The outer CAD-to-SimReady agent owns selection, inspection and
acceptance; upstream usd-cli owns low-level rendering and backend readiness.

Upstream skill:
https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/agentic/.agents/skills/usd-cli/SKILL.md

Command reference:
https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/apps/usd_cli/docs/cli-reference.md

## Prerequisites

Use the pinned `content-agents` tooling target from local preflight and follow
[agentic setup](../content-agents/agentic.md). This is required even for render-only
requests. Read upstream usd-cli setup/session instructions and complete
`usd-cli render-probe --require-engine ovrtx` on the chosen backend. Local OVRTX
runtime provisioning or explicitly configured remote OVRTX is managed upstream;
there is no local Docker deployment or REST endpoint wrapper.

### Local OVRTX on shared Linux workspaces

If the probe reports `ovrtx runtime path crosses replaceable shared ancestor`,
set `WU_OVRTX_VENV_DIR` **before** starting the output-root usd-cli session.
Choose a private runtime location outside the shared directory. A mode-0700
child under a group-writable parent is still replaceable. Check the entire
parent chain, including your home directory. Ask the host owner for a private
location if needed. Leave shared directory permissions unchanged.

For example, set `PRIVATE_ROOT` to an absolute, owner-controlled directory
with no replaceable shared ancestor. Use the environment from preflight:

```bash
export WU_OVRTX_VENV_DIR="${PRIVATE_ROOT:?set a private runtime root}/ovrtx_venv"
cd "$OUT" && "$USD_CLI" --json render-probe --require-engine ovrtx
```

If the failed probe already started a daemon, follow the pinned usd-cli
session instructions to restart your own session with the new environment.
Keep the workflow output root unchanged. Require a successful probe with
`ready: true` before rendering. Record a failed retry as blocked.

## Instructions

Follow this checklist in order. Stop at the first step that fails and report
the render `blocked` with that step's evidence; never skip ahead.

1. **Final USD:** resolve the exact final locally conformed USD and its
   dependency closure, preserving source bytes. If none exists, stop: `blocked`
   (no final USD).
2. **Probe:** run `usd-cli render-probe --require-engine ovrtx` and keep its
   output. If OVRTX is unavailable, stop: `blocked` (OVRTX unavailable). A local
   preview, viewport capture or placeholder image is never final evidence.
3. **Session:** use one upstream-owned session/sidecar and serial scene
   operations. Follow the upstream initialization and session rules; do not
   start a competing sidecar or reconfigure a domain-owned session. Run every
   final-render usd-cli command, including the step 2 probe, from the workflow
   output root (`cd "$OUT"`) by its absolute path in the pinned checkout. Its
   per-project daemon then serves `$OUT`, whose default `server.allowed_roots`
   covers every stage's output, including the final USD; that daemon is the one
   final-render session. A daemon started from the upstream checkout or a domain
   run directory refuses the final USD as "outside server.allowed_roots".
4. **Render:** open the final USD, inspect hierarchy and bounds, select useful
   framing, then render through OVRTX as a detached job.
5. **Wait:** call `usd-cli wait <job-id>` until the job completes. A launched
   job is not success.
6. **Non-empty PNG:** confirm the actual returned PNG path exists and is
   non-empty.
7. **Inspect:** check subject coverage from the same render when available.
   Zero foreground coverage or fully transparent alpha blocks handoff. The
   pinned renderer can return RGB without coverage. For RGB and supplied
   thumbnails, low contrast alone is a warning. Always open the PNG and check the correct asset, usable framing and
   nonblank appearance. Missing, blank, wrong or unreviewed output fails.
8. **Hand off:** write the stage report (input USD path/digest, native render
   response and readiness evidence paths, PNG path, inspection result, status,
   failure reason), preserving native evidence unchanged, then pass the accepted
   PNG to `assemble-package-source` as the thumbnail.

## Guardrails

- Do not deploy, start or tear down service containers or REST wrappers (no
  `docker run`, `docker compose` or Kubernetes); OVRTX provisioning belongs to
  upstream usd-cli setup.
- Do not use `sudo`, install system packages, pipe remote scripts to a shell or
  change GPU drivers to make the probe pass; report the blocker instead.
- Never print tokens, API keys or credential files in commands or reports.
- Run only `usd-cli` subcommands from the pinned upstream reference or its live
  `--help`.

## Command Pattern

After upstream project/session initialization, from the pinned checkout's venv:

```bash
usd-cli open /absolute/path/to/final.usd
usd-cli render --mode quality --res 768x576 --detach \
  --output /absolute/output/pipeline/06_render/thumbnail.png
```

Capture the returned job ID and call `usd-cli wait <job-id>` separately. Follow
live `--help`; renderer selection belongs to the session, not a per-command
backend override. For turntables use the upstream `--orbit` capability and
retain the returned frame/evidence paths instead of implementing a renderer.

## Pass/Fail Policy

A job being launched is not success. Require its completed native response and
direct inspection of the actual image. Do not substitute earlier Material,
Physics or Texture images for final USD renders. Required-render failure blocks
that deliverable; optional diagnostic failure is recorded for remediation.

## Next Steps

Set `render_preview_path` to the accepted PNG and use it as the thumbnail for
`assemble-package-source`. Preserve reports under `pipeline/`; package only
`deliverable/`. No service-response or session schema is fabricated locally.
