# SimReady Validate Profile

## When to Use

Use this reference after Content Agents assignment, post-assignment
`simready-conform-profile`, `validate-usd-minimum`, and `omni-asset-validate`
have run, and the user has selected, or needs help selecting, a SimReady
Foundation profile. This is a validation-only skill: it reports profile
conformance and blockers, but does not repair or stamp assets unless explicitly
requested. For end-to-end CAD-to-SimReady workflows where material/physics
assignment will run, do not run this reference before Content Agents. The only
pre-assignment validation gate should be `validate-usd-minimum`.

SimReady Foundation organizes validation in four layers:

- Requirements: atomic checks such as `UN.006` or `VG.MESH.001`
- Capabilities: grouped requirements such as `units` or `geometry`
- Features: use-case bundles such as `FET001_BASE_NEUTRAL`
- Profiles: named bundles of features such as robotics prop or robot-body profiles

## Dependency Check

Use the validation-only PyPI runtime in `../../upstream-versions.lock.json`:
`simready-validate`, `simready-foundation-tier-core`, `usd-validation-nvidia`,
`usd-profiles-nvidia` and the complete exact transitive package set. Foundation
release and profile defaults are centralized in that lock; do not copy a tag or
profile version into a caller.

- Upstream: https://github.com/NVIDIA/simready-foundation
- OpenUSD provider: `usd-exchange>=3.0.1,<3.1` from
  https://github.com/NVIDIA-Omniverse/usd-exchange. The runtime pins its exact version.
- Prefer the prepared `PHYSICAL_AI_PREFLIGHT_MANIFEST`. With
  `PHYSICAL_AI_REQUIRE_PREFLIGHT=1`, a missing ready `simready_validate` entry blocks.
- Validation-only preflight uses `--targets validation` and requires no Git checkout.
  It installs the locked runtime in a dedicated venv. `scripts/run.py` installs
  nothing: it uses the manifest's ready executable, then `simready-validate` on
  `PATH`; otherwise it reports `BLOCKED` with that preflight command as `next_step`.
- `--no-deps` for the validator deliberately retains Exchange as the sole `pxr`
  provider. All other mandatory dependencies are installed and checked from the lock.
- The Git checkout at `git_upstreams.simready_foundation.ref` supplies upstream
  skills and package scripts only. Prepare it with `--targets foundation-tools`
  when conformance or packaging is requested. It is not the validation catalog.

Check dependencies with `python3 scripts/check_dependencies.py --report dependency-check.json`.
The validator auto-discovers installed tier profiles, features and rules. A
`--foundation-root` / `SIMREADY_FOUNDATION_ROOT` supplies authoring-tool custody;
it does not replace installed tier validation specs. `--foundation-spec-root` /
`SIMREADY_FOUNDATION_SPEC_ROOT` is an explicit source-catalog override for audited
runs; never silently substitute the checkout's historical `nv_core/sr_specs/docs`.
Legacy checkout discovery variables `$OMNIVERSE_CAD_TO_SIMREADY_UPSTREAM_ROOT/simready-foundation`
and `$HOME/.omniverse-cad-to-simready/upstreams/simready-foundation` remain usable
for authoring tools.

## Current Capability Boundary

The installed default profile adds semantic labels, thumbnail and provenance
requirements. This migration does not provision their missing authoring inputs.
If validation identifies a requirement that cannot currently be met or routed,
report the requirement and missing capability, keep the migration draft, and
stop. Do not fabricate provenance, render evidence, semantic labels or benchmark
scores. Supporting the complete new profile is a separate decision; this change
makes no workflow-release qualification claim.

## Target Selection

Profiles are loaded from the installed Foundation release. The default bare name
comes from `simready.default_profile` in the lock. A bare profile selects its
highest stable version not marked draft, deprecated, prerelease or pre_release,
matching WU #2347/#2384. An explicit version must exist in the selected catalog.

Use `Robotics-Prop` for a generic prop and `Robot-Body` for a robot, unless the
user chooses another installed profile. Historical names are not silently
aliased to a different profile. Omitting `--profile-version` is the normal path;
the report records the resolved version from the installed release.

## Instructions

1. Confirm the asset is an existing USD asset path.
2. Confirm Content Agents and post-assignment conformance have already run when
   property assignment is in scope. If the request is explicitly
   validation-only or property assignment was skipped, record that exception.
3. Confirm earlier validation has passed, or state that minimum USD and generic Asset Validator checks should run first.
4. Select a formal SimReady Foundation profile from user intent and asset type.
5. For authoring tools, resolve the SimReady Foundation source checkout from `--foundation-root` or `SIMREADY_FOUNDATION_ROOT`; alternatively resolve specs from `--foundation-spec-root` or `SIMREADY_FOUNDATION_SPEC_ROOT`. If no path is configured, use `$OMNIVERSE_CAD_TO_SIMREADY_UPSTREAM_ROOT/simready-foundation` or `$HOME/.omniverse-cad-to-simready/upstreams/simready-foundation`, checked out to the ref pinned in `upstream-versions.lock.json`.
6. Run this reference's portable `scripts/run.py`, which uses the preflight-provisioned SimReady runtime and its installed tier catalog through the Foundation validator. If no runtime is provisioned, it stops as `BLOCKED` and installs nothing.
7. Parse profile, feature, requirement, issue, warning, and error results from the Foundation validation runtime.
8. Normalize requirement codes using the shared namespace rule and omit any `@version` suffix for policy comparisons. Preserve original issues in reports. Inspect the asset topology with OpenUSD. Treat `RB.MB.001` as non-blocking when the asset has only one mesh component or one `GeomSubset` component, because there is no reusable multi-body component structure to promote. Preserve the ignored issue under `ignored_issues`, add a warning, and pass the profile if no other failures remain.
9. Preserve the native catalog's optional-requirement and blocking-failure classification. Fail when a selected feature has a blocking failure or any required issue has `ERROR` or `FAILURE` severity after applying the single-component `RB.MB.001` policy.
10. Report a structured SimReady profile validation result.

## CLI Pattern

Prefer the installed reference-local script for runtime checks:

```bash
python3 scripts/run.py asset.usda \
  --profile Robotics-Prop \
  --report report.json

SIMREADY_FOUNDATION_ROOT=/path/to/simready-foundation \
  python3 scripts/run.py asset.usda --profile Robotics-Prop --report report.json

python3 scripts/run.py asset.usda \
  --profile Robot-Body \
  --foundation-root /path/to/simready-foundation \
  --report report.json
```

Do not use `--fix`, `--stamp`, or profile adaptation unless the user explicitly asks for those operations.

When running from outside the reference directory, use the installed reference path:

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/simready-validate/scripts/run.py asset.usda --profile Robotics-Prop --report report.json
```

## Output Format

Reports should follow:

```text
scripts/report_schema.json
```

Include:

- `asset_path`
- `validator_skill`
- `validator_tool`
- `passed`
- `status`
- `profile_name`
- `profile_target`
- `command`
- `available_profiles`
- `profile_results`
- `feature_results`
- `requirement_counts`
- `issue_counts`
- `issues`
- `ignored_issues`
- `asset_topology`
- `validation_policy`
- `warnings`
- `errors`
- `next_step`

## Pass/Fail Policy

Fail when:

- required validator dependencies are missing
- the selected SimReady Foundation profile is unknown or not present in `profiles.toml`
- the Foundation validation runtime returns `FAIL` or `ERROR`
- any issue has severity `ERROR` or `FAILURE` after the single-component `RB.MB.001` policy is applied
- any selected feature reports blocking failed requirements after the single-component `RB.MB.001` policy is applied

Warn when:

- the target is narrower than the user's stated use case
- profile stamping or adaptation is requested but not available in the runtime
- `RB.MB.001` is ignored as non-blocking because the USD has only one mesh component or one `GeomSubset` component

## Next Steps

Use this handoff:

| Result | Next step |
|---|---|
| Passes selected profile | Report validation result and preserve the JSON report. |
| Fails selected profile feature | Send issues to a post-assignment repair loop through `simready-conform-profile`, then rerun this reference on the newest authored USD. |
| SimReady Foundation runtime blocked | Check with `--targets validation`. If the runtime is missing, get operator approval and rerun with `--install`. Source the resulting env file and retry. |
