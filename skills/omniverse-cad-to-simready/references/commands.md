# CAD to SimReady Command Patterns

Use the router and referenced installed reference scripts, not a single workflow
CLI. The default assignment path uses only the upstream v0.6 Material, Physics and optional Texture
skills. Read `content-agents/agentic.md` and prepare that separate runtime before
assignment. Resolve the shared upstream root and pass it to local preflight.
The manifest prepares local stages and agentic tooling; domain readiness is checked upstream.
The examples check existing dependencies. If preflight reports a blocker, stop
and show the missing dependencies. Rerun with `--install` only after the operator approves setup.

For Gaussian splat conversion, use the existing conversion-only path:

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/preflight/scripts/preflight.py \
  --targets conversion,validation \
  --source-asset /path/to/scene.ply \
  --skip-content-agents \
  --env-file /path/to/output_dir/cad-to-simready-preflight.env \
  --report /path/to/output_dir/cad-to-simready-preflight.json

. /path/to/output_dir/cad-to-simready-preflight.env

python3 /path/to/skills/omniverse-cad-to-simready/references/convert-to-usd/scripts/run.py \
  /path/to/scene.ply /path/to/output_dir/conversion \
  --report /path/to/output_dir/conversion.json

python3 /path/to/skills/omniverse-cad-to-simready/references/validate-usd-minimum/scripts/run.py \
  /path/to/output_dir/conversion/scene.usda \
  --report /path/to/output_dir/minimum-usd.json
```

For a nonstandard splat PLY without the standard header signature, add
`--source-format gsplat` to preflight. Do not continue to property assignment
or physics conformance without separate simulation geometry.

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/preflight/scripts/preflight.py \
  --targets conversion,validation,content-agents \
  --upstream-root "${PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT:-$HOME/.physical-ai-skill-hub/upstreams}" \
  --env-file /path/to/output_dir/cad-to-simready-preflight.env \
  --report /path/to/output_dir/cad-to-simready-preflight.json \
  --markdown-report /path/to/output_dir/cad-to-simready-preflight.md

. /path/to/output_dir/cad-to-simready-preflight.env

python3 /path/to/skills/omniverse-cad-to-simready/references/convert-to-usd/scripts/run.py \
  /path/to/source_asset /path/to/output_dir/conversion \
  --report /path/to/output_dir/conversion.json

python3 /path/to/skills/omniverse-cad-to-simready/references/validate-usd-minimum/scripts/run.py \
  /path/to/output.usda \
  --report /path/to/output_dir/minimum-usd.json

```

Run Material, Physics and optional Texture separately, following these installed references:

1. `content-agents/references/content-workflow-material/README.md`
2. `content-agents/references/content-workflow-physics/README.md`
3. `content-agents/references/content-workflow-texture/README.md` only if requested

Inspect each upstream acceptance report before proceeding. Set the next input
to the accepted Physics USD path, then restore the local preflight environment.
The following paths are examples, not assumed upstream filenames:

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/simready-conform-profile/scripts/run.py \
  /path/to/output_dir/assignment/physics/output_physics.usd \
  --output-dir /path/to/output_dir/conform \
  --profile Robotics-Prop \
  --pipeline-step content-workflow-material \
  --pipeline-step content-workflow-physics \
  --report /path/to/output_dir/conform/simready-conform-profile.json \
  --markdown-report /path/to/output_dir/conform/simready-conform-profile.md

python3 /path/to/skills/omniverse-cad-to-simready/references/omni-asset-validate/scripts/run.py \
  /path/to/conformed_output.usd \
  --report /path/to/output_dir/asset-validator.json

python3 /path/to/skills/omniverse-cad-to-simready/references/omni-asset-validate-geometry/scripts/run.py \
  /path/to/conformed_output.usd \
  --report /path/to/output_dir/geometry.json

python3 /path/to/skills/omniverse-cad-to-simready/references/omni-asset-validate-physics/scripts/run.py \
  /path/to/conformed_output.usd \
  --report /path/to/output_dir/physics.json

python3 /path/to/skills/omniverse-cad-to-simready/references/simready-validate/scripts/run.py \
  /path/to/conformed_output.usd \
  --profile Robotics-Prop \
  --report /path/to/output_dir/simready-profile.json

```

For requested final renders, follow `render-usd/README.md` using upstream usd-cli
on the final conformed USD. Inspect its accepted PNG and write the local render
report before using that actual path as the package thumbnail below.

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/assemble-package-source/scripts/run.py \
  /path/to/conformed_output.usd \
  /path/to/output_root \
  --asset-name asset_name \
  --thumbnail /path/to/output_root/pipeline/06_render/thumbnail.png \
  --report /path/to/output_root/pipeline/assembly-report.json

# Inspect all thumbnails first. Use visible only if each shows the intended subject.
python3 /path/to/skills/omniverse-cad-to-simready/references/nv-core-package-sample/scripts/run.py \
  --thumbnail-review visible \
  /path/to/output_root/deliverable/asset_name \
  --name asset_name \
  --version 1.0.0 \
  --license LicenseRef-Proprietary \
  --root-usd simready_usd/sm_asset_name_01.usd \
  --report /path/to/output_root/pipeline/07_package/package-create.json

python3 /path/to/skills/omniverse-cad-to-simready/references/nv-core-package-sample-validation/scripts/run.py \
  /path/to/output_root/deliverable/asset_name/com.nvidia.simready.packaging.json \
  --report /path/to/output_root/pipeline/07_package/package-validation.json
```

Treat FET000, FET001, FET004, and FET005 as lower-level upstream skills
selected by `simready-conform-profile`. Use the accepted Physics USD path normalized into
the local assignment summary as conformance input, then use the concrete
`output_usd_path` from the conformance report as `/path/to/conformed_output.usd`
for validation, rendering, and packaging. When property assignment will run, do
not call FET001 or any other FET helper before Content Agents. Run the FET001
flow only in the post-assignment conformance pass when the latest
assignment-authored USD has `metersPerUnit != 1.0` or validation reports `UN.007`.
The FET005 helper requires explicit visually selected points; do not invent
them from a placeholder command.

Use each assignment's accepted durable output and native evidence instead of
assuming legacy `output_usd_path` service reports exist. Normalize the accepted
paths into the local consolidated report only after the domain gates pass.

For package creation, keep `pipeline/` and `deliverable/` separate. Reports,
intermediate USDs, assignment outputs, and validation JSON stay under
`pipeline/`. The only folder passed to `nv-core-package-sample` is the clean
`deliverable_root` from the `assemble-package-source` report
(`deliverable/<asset>/`); rerun the selected asset profile on `root_usd_path`
after assembly and before claiming a final asset pass.

For conversion-only or validation-only requests that do not request renders,
use `--skip-content-agents`. For Texture read
`content-agents/references/content-workflow-texture/README.md`; use the selected
focused upstream commands and preserve the exact publication receipt.
