# CAD-to-SimReady 0.3.0 recovery guide

Use these steps on Linux x86-64 with the installed skill and its pinned Content
Agents v0.6.2 checkout. Keep the original files. Work on a copy and stop at the
first failed check. See the [runner guide](content-agents/agentic.md) for
supported launches and the [conversion guide](convert-to-usd/README.md) for
the native Windows conversion-only route.

## Scale and input checks

For Robotics-Prop, `Box.glb` can convert to a USD with `metersPerUnit = 0.01`.
The unit policy can stop conformance even when the conversion succeeded.
Neither `--source-units` nor `--source-up-axis` applies to GLB or glTF.
Avoid a root-scale correction. Millimetre assemblies can also put Physics
bodies far from their intended positions.

If a faithful new export is possible, export the original in metres. A unitless
STL, OBJ or PLY is an option if the recipient accepts the conversion losses.
STL loses textures and material bindings. If the required appearance, scale
or axes cannot be preserved, stop and request a suitable source.

Use a dedicated Bash session with the local skill environment active. Set
`SKILL_ROOT` to the absolute installed skill directory and `RUN_PARENT` to a
private writable directory outside the deliverable. Run each block separately.
Check its exit status before moving on.

```bash
umask 077
RUN="$(mktemp -d "${RUN_PARENT:?Set a private output parent}/cad03.XXXXXXXX")"
test -d "${RUN:?Could not create a run directory}"
```

For a unitless export whose coordinates are **known** to be metres, set
`SOURCE` to its absolute path. Add `--source-up-axis Y` or `--source-up-axis Z`
only if the source axis is known.

```bash
python3 "${SKILL_ROOT:?Set the installed skill directory}/references/convert-to-usd/scripts/run.py" \
  "${SOURCE:?Set the source file}" "$RUN/conversion" \
  --source-units m --report "$RUN/conversion-report.json"
```

Verify success, `metersPerUnit = 1`, expected dimensions and orientation.
Follow the normal minimum validation and asset context steps. For an existing
converted USD, verify these same conditions before using it.

## Default sign-in and an optional provider diagnostic

Default ChatGPT sign-in can fail with `model_not_found` before Material starts.
An executable override can pass a direct probe and still fail in the child
process. Use the [runner checks](content-agents/agentic.md) for the selected
runner. If it fails, stop assignment. Conversion alone remains available with
`--skip-content-agents` when no assignment, Texture or rendering is requested.

The following **operator-only diagnostic** uses an explicitly selected
Responses-compatible provider. It is outside the supported v0.6.2 workflow.
It does not repair default sign-in or qualify a provider. Never switch to it
automatically. Use it only with explicit approval for the provider, data,
model calls and charges. If unavailable, omit this diagnostic and report
assignment as blocked.

### 1. Prepare isolated access

Obtain a key from your approved provider's key-management page or your
organization's secret manager. Have the secret manager inject it as
`CAD_RESPONSES_API_KEY` into this session. A ChatGPT subscription does not
supply this key. Keep its value out of commands, files, reports and logs.

Ask the provider administrator for the exact HTTPS API root and a model ID
enabled for Responses and tool use. There is no universal customer URL.
For example, if the full endpoint is `https://provider.example/v1/responses`,
the root for Physics is `https://provider.example/v1` and Material uses the
full endpoint. Replace the example with the approved deployment. Use the same
model throughout. Set `CONTENT_AGENTS_UPSTREAM_ROOT` to the absolute v0.6.2
checkout with its environment prepared.

```bash
unset CONTENT_WORKFLOW_CODEX_EXECUTABLE
CODEX="${CONTENT_AGENTS_UPSTREAM_ROOT:?Set the checkout}/agentic/packages/content_workflow_cli/node_modules/.bin/codex"
"$CODEX" --version
```

Stop if the bundled executable is missing or differs from 0.147.0. In this
isolated diagnostic, do not run `codex login` or `content-workflow-cli auth status`.
The latter can ignore the custom provider and contact the default service.
Keep existing login files out of this environment. Enter only the non-secret URL and model.

```bash
read -r -p 'Approved HTTPS API root including the version path: ' CAD_PROVIDER_BASE
read -r -p 'Approved model ID: ' MODEL
export CAD_PROVIDER_BASE MODEL
export CODEX_HOME="${RUN:?Create the private run directory}/codex-home"
python3 - <<'PY'
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

base = os.environ["CAD_PROVIDER_BASE"]
url = urlsplit(base)
if (url.scheme != "https" or not url.hostname or url.username is not None
        or url.query or url.fragment or base.endswith(("/", "/responses"))
        or any(char.isspace() for char in base)):
    raise SystemExit("Use an approved HTTPS API root without credentials or a trailing slash")
if not os.environ.get("CAD_RESPONSES_API_KEY") or not os.environ.get("MODEL"):
    raise SystemExit("Missing provider key or model")
home = Path(os.environ["CODEX_HOME"])
home.mkdir(mode=0o700)
provider = dict(name="provider", base_url=base,
                env_key="CAD_RESPONSES_API_KEY", wire_api="responses")
with (home / "config.toml").open("x", encoding="utf-8") as f:
    f.write('model_provider = "provider"\n[model_providers.provider]\n')
    for k, v in provider.items():
        f.write(f"{k} = {json.dumps(v, ensure_ascii=False)}\n")
with (home / "physics-provider.json").open("x", encoding="utf-8") as f:
    json.dump(dict(model_provider="provider", model_providers={"provider": provider}), f)
PY
```

### 2. Check the selected runner

The probe must exit successfully and write the marker. If authentication,
model access or sandbox setup fails, stop. Use a provisioned host or contact
the host administrator for an approved policy. Do not weaken host protections.

```bash
(
  set -eu
  probe="$(mktemp -d "$RUN/probe.XXXXXXXX")"
  "$CODEX" exec --ephemeral --skip-git-repo-check --sandbox workspace-write \
    --model "$MODEL" --cd "$probe" \
    'Run printf ok > .codex-smoke in this workspace using the command tool. Then reply OK.' </dev/null
  test "$(cat "$probe/.codex-smoke")" = ok
)
```

### 3. Run and inspect Material

Set `INPUT_USD` to the absolute path of the validated USD and `ASSET_CONTEXT`
to a readable text file describing the intended appearance and use. This
example assumes no reference photos. For photos, include the reference images
as described in the [Material guide](content-agents/references/content-workflow-material/README.md).
Use the shipped palette with its matching libraries and a configured OVRTX
renderer. If the renderer cannot use a shared environment, have the operator
configure a private one before starting the renderer and repeat the probe.

```bash
M="$(mktemp -d "$RUN/material.XXXXXXXX")"
(
  set -eu
  test -d "${M:?Missing Material directory}"
  cd "$CONTENT_AGENTS_UPSTREAM_ROOT"
  . .venv/bin/activate
  palette="$CONTENT_AGENTS_UPSTREAM_ROOT/apps/material_agent/data/materials/material_libs_default/materials.yaml"
  test -r "$palette"
  test -r "${INPUT_USD:?Set the validated USD path}"
  test -r "${ASSET_CONTEXT:?Set the context file path}"
  cat > "$M-layout.md" <<EOF
Preserve existing bound looks and connected textures. Assign unbound surfaces only.
For each preserved group in reviewed_no_override, supply prim_paths and a
nonempty rationale. Omit material_name and material_path from that group.
Render separate verification and turntable jobs at 768x768 or smaller.
Use --orbit 4 --output "$M/final_renders/verification/view.png".
Use --orbit 24 --output "$M/final_renders/turntable/turntable.png".
EOF
  usd-cli render-probe --require-engine ovrtx
  content-workflow-cli materials assign \
    --usd "$INPUT_USD" --reference "$ASSET_CONTEXT" --materials-yaml "$palette" \
    --respect-existing-material-bindings \
    --output-dir "$M" --output-usd "$M/material.usd" \
    --additional-instructions-file "$M-layout.md" \
    --runner codex --prompt-mode skill-routed --optimizer-selection agent \
    --vqa-refinement-max-iterations 3 \
    --codex-responses-url "$CAD_PROVIDER_BASE/responses" \
    --codex-api-key-env CAD_RESPONSES_API_KEY --model "$MODEL" </dev/null
  test -s "$M/material.usd"
)
```

Require a passing workflow manifest, a `material_output_published` trace event,
the published USD and the [native visual verdict and digest checks](content-agents/agentic.md).
Compare the actual bindings, source textures and finish against the original.
Check that the subject is in frame in both sets of renders. If the turntable
is red or disagrees with the verification views, preserve both sets and
inspect the saved USD from the same angle in a fresh OVRTX session. Do not
force a red material or substitute frames. If the discrepancy persists, stop.
Use a new directory for any approved retry. Do not save the review session
over the asset.

### 4. Check and run Physics

For absolute texture paths (7231912), open a **copy** of the accepted Material
stage in a USD editor. In the Material network select each texture shader.
Copy its image into a `textures` folder beside the layer that authors the
texture, keeping distinct files under distinct names. Set the texture file
input to `./textures/<filename>` in that layer and save. Do the same for
each tile in a tile set, retaining the tile pattern in the input. Move the
copied folder to a new location. Set `PHYSICS_INPUT` to the moved USD and check it with OpenUSD:

```bash
python3 - "$PHYSICS_INPUT" <<'PY'
import sys
from pathlib import Path
from pxr import UsdUtils
root = Path(sys.argv[1]).resolve(strict=True)
layers, assets, missing = UsdUtils.ComputeAllDependencies(str(root))
if not layers or missing or any(not Path(p).resolve().is_relative_to(root.parent) for p in assets):
    raise SystemExit("Stop and repair unresolved or external texture paths")
PY
```

Reopen it without
the original texture directory available and compare its bindings and OVRTX
views with the accepted Material result. Stop if any dependency or look differs.

Follow the [textured Material handoff](content-agents/references/content-workflow-physics/README.md#textured-material-handoff).
Set `PHYSICS_INPUT` to the absolute path of the accepted `$M/material.usd`
or its separately verified self-contained copy. Keep the publication intact.

```bash
(
  set -eu
  cd "$CONTENT_AGENTS_UPSTREAM_ROOT"
  . .venv/bin/activate
  content-workflow-cli preflight physics-runtime --no-install-missing \
    --repo-root "$CONTENT_AGENTS_UPSTREAM_ROOT" --report "$RUN/physics-preflight.json"
)
```

Read the report and stop if anything is missing or blocked. Installation needs
separate approval. Physics takes the JSON configuration, without the two
Material provider flags. For a single mesh with a handle or opening, add
`--collision-approximation convexDecomposition` as described in the
[Physics guide](content-agents/references/content-workflow-physics/README.md).

```bash
P="$(mktemp -d "$RUN/physics.XXXXXXXX")"
(
  set -eu
  test -d "${P:?Missing Physics directory}"
  test -s "${PHYSICS_INPUT:?Set the verified Physics input}"
  test -s "$M/material.usd"
  cd "$CONTENT_AGENTS_UPSTREAM_ROOT"
  . .venv/bin/activate
  content-workflow-cli physics apply \
    --usd "$PHYSICS_INPUT" --output-dir "$P" --output-usd "$P/physics.usd" \
    --runner codex --prompt-mode skill-routed --optimizer-selection agent \
    --visual-validation-max-iterations 3 \
    --codex-config-json "$(cat "$CODEX_HOME/physics-provider.json")" \
    --model "$MODEL" </dev/null
  test -s "$P/physics.usd"
)
```

Require a passing manifest, runtime simulation and visual review for the same
Physics USD. Preserve the evidence in the private run directory. Close the
dedicated session to remove provider settings from subsequent commands.
Use the normal skill environment for conformance, validation and final
rendering. A successful diagnostic alone cannot authorize delivery.

## Before sharing a package

1. Start with a fresh output folder. [Assemble](assemble-package-source/README.md)
   only the accepted final asset, intended dependencies, provenance and approved
   thumbnail. Keep reports and all provider configuration outside the package.
2. [Create](nv-core-package-sample/README.md) from the assembly report's
   `deliverable_root`. Inspect every file, including hidden files, the USD
   metadata and the bill of materials. Check for local source paths, unrelated
   files and sensitive text. File and path checks cannot certify contents.
3. If anything is unexpected, withhold the package and reassemble from clean
   inputs. After a failed assembly, prefer an empty output folder. Use
   `--overwrite` only when replacing that deliverable is approved and all
   inputs are outside it.
4. [Validate](nv-core-package-sample-validation/README.md), run the applicable
   native profile checks and reopen a moved copy with its original source
   unavailable. Confirm geometry, units, textures and appearance before sharing.
   If sensitive material has already been sent, follow your organization's
   incident response process.
