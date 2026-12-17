# CAD to SimReady Preflight

For a Codex workspace-write failure on native Ubuntu 24.04, see
[the AppArmor readiness check](../content-agents/agentic.md#native-ubuntu-2404-sandbox-readiness).

## When to Use

Preflight checks the selected converters, validators and Content Agents tooling
and writes a readiness report. A missing dependency blocks the selected stage.
Tell the operator what is missing and get approval before rerunning with
`--install`. That flag allows preflight to clone or update checkouts, run
`uv sync` and create validation environments. Content Agents setup is a separate
operator step even with `--install`. If its entry points are missing, follow the
[tooling instructions](../content-agents/agentic.md#checkout-and-tooling-readiness)
and rerun preflight with `--check-only`.

The default check makes no downloads. During `--install`, preflight announces
Git clone and fetch steps on stderr. If Git reports no progress for about
60 seconds, inspect the blocked step in the JSON report and check your proxy
and connectivity before retrying. A missing optional guidance checkout can
still use its pinned fallback. Keep credentials out of reports.

## Prerequisites and sources

Python 3.12, uv and Git are required; Git LFS is needed for LFS source assets.
If uv is missing: `curl -LsSf https://astral.sh/uv/install.sh | sh`.

`../../upstream-versions.lock.json` records baseline refs and commits:

- Content Agents v0.6.2: https://github.com/nvidia-omniverse/content-agents
- CAD guidance v0.4.0: https://github.com/NVIDIA-Omniverse/usd-convert-cad
- General 3D assets v2.0.0: https://github.com/NVIDIA-Omniverse/usd-convert-asset
- Gaussian splats v0.2.1: https://github.com/NVIDIA-Omniverse/usd-convert-gsplat
- SimReady Foundation (ref from the lock): https://github.com/NVIDIA/simready-foundation
- OpenUSD runtime usd-exchange 3.0.1: https://github.com/NVIDIA-Omniverse/usd-exchange

The CAD wheel and local SimReady runtime package baselines are recorded separately.
Content Agents uses its own upstream setup/venv. Its runtime qualification is
recorded under `content_agents_qualification` in the lock.

See [public dependency baseline](public-dependencies.md) for the verified public
versions, optional tools that are not currently integrated, and the separate
Content Agents renderer compatibility constraint.

## Command pattern

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/preflight/scripts/preflight.py \
  --source-asset /path/to/source.step --output-root /path/to/output \
  --targets conversion,validation,foundation-tools,content-agents \
  --env-file /path/to/output/preflight.env \
  --report /path/to/output/preflight.json \
  --markdown-report /path/to/output/preflight.md
. /path/to/output/preflight.env
```

Use `--targets content-agents` for only agentic tooling; it also supports
render-only or Texture-only requests. Use `--skip-content-agents` when assignment,
Texture and rendering are all out of scope. `--check-only` explicitly selects the default check. `--no-update` verifies compatible releases
without moving existing checkouts. Deployment flags are no longer supported.

Resolve clones under `${PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT:-$HOME/.physical-ai-skill-hub/upstreams}`.
`--upstream-root` and per-upstream variables such as `CONTENT_AGENTS_UPSTREAM_ROOT`
override discovery. User-owned overrides are checked against the compatible release range, never
silently changed. Do not scan broad developer workspaces.

Preflight scopes checks through `--source-asset`, `--source-format`, or explicit
`--conversion-tools`. It reports selected conversion tools and route-selection
reason, but converter references decide actual format support. URDF/MJCF use
repo Python conversion tools.

For `.ply` input, preflight reads only the PLY header to distinguish an ordinary
mesh from a Gaussian splat. Use `--source-format gsplat` for a nonstandard splat
header.

Validation prepares two locked PyPI environments:
`simready-validate` includes the Foundation tier; `asset-validator` runs the
ordinary USD rules without Foundation plugins. Both use the locked validator
versions. This keeps generic validation separate from profile-selected rules
and optional features. Preflight probes OpenUSD Python APIs and the prepared CLI.
The shared resolver uses the manifest's prepared CLI first, then CLIs on `PATH`,
and retains `omni_asset_validate` as a legacy fallback. `--targets validation`
does not clone Foundation. `foundation-tools` prepares the locked Git checkout
for upstream conformance skills and package scripts. It reports
request input readiness and verifies output-root writability.

## Manifest and environment

Source the generated env file. It exports `PHYSICAL_AI_PREFLIGHT_MANIFEST`,
`PHYSICAL_AI_REQUIRE_PREFLIGHT=1`, upstream roots, local runtime paths and
`CONTENT_WORKFLOW_CLI` / `USD_CLI` when their tooling is ready. It prepends the
ready pinned validation venv to `PATH`, followed by the local project `.venv/bin`
where available. OpenUSD checks use the SimReady interpreter; the shared Asset
Validator resolver selects the prepared base CLI from the required manifest,
even when called from the SimReady interpreter. Both work without a development checkout. Run upstream
commands in their own subshell/environment.

Stage scripts resolve each tool from this manifest first, then from `PATH`. The
MuJoCo and URDF converters have no manifest entry: they are found only on `PATH`
or in the running Python's scripts folder.

A `content_agents` runtime entry uses `readiness_scope=tooling-only`: it verifies
the four required upstream skill paths and the two executable entry points.
It does not prove runner authentication, GPU/render readiness, simulation or
Texture generator availability. Complete those selected domain checks using
[content-agents/agentic.md](../content-agents/agentic.md) before asset operations.
No REST URLs, copied provider credentials or Docker topology are exported.
Command output is redacted; keep secrets in the selected upstream environment.

## Pass/Fail Policy

Tooling passes only when each selected dependency is ready or explicitly skipped.
A missing pinned checkout, skill path or executable blocks the
selected target. Exception: the `usd-convert-cad` and `usd-convert-asset`
checkouts are optional format guidance (the wheels are the runtimes), so a
missing one, including an offline or `--check-only` run, is `skipped` and the
converter wrapper uses its pinned format snapshot. A present checkout must still
match its pin. Do not invoke setup on a failed checkout pin. Domain execution
readiness remains separate and must not be inferred from manifest `ready`.

## Next Steps

Run the installed atomic references using the manifest. Read the selected
upstream domain skills for assignment, Texture and rendering; retain their
native evidence and return accepted outputs to local conformance/validation.

## Version compatibility

The lock records minimum/tested release baselines, not a patch-version ceiling.
Python requirements allow `>=baseline,<next-minor`; for example Content Agents
accepts stable `>=0.6.2,<0.7` tags and CAD accepts `>=0.4.0,<0.5`.
Calendar versions follow the same rule (Foundation uses the release recorded in the lock; the SimReady runtime set pins exact versions).
Prerelease, development and local builds are not implicitly admitted.

New managed Git clones start from the recorded baseline. Existing checkouts at
compatible release tags are retained, including user overrides; untagged commits
still need to match the recorded baseline commit. No automatic downgrade is
performed for compatible patches. Python installers resolve within the allowed
range. Reports record observed versions and Git commits; acceptance by the range
is not a claim that every future patch has passed our E2E qualification.
The Gaussian splat runtime uses the public wheel recorded in the lock.
