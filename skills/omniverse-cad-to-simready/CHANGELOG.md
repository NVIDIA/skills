# CAD-to-SimReady Changelog

## 0.3.0 (Unreleased)

### Changed

- Preflight checks existing dependencies by default. Installation for the selected
  targets requires explicit operator approval and the `--install` flag.
- Updated the CAD runtime baseline and upstream guidance to public
  `usd-convert-cad` 0.4.0, accepting stable patches `>=0.4.0,<0.5` in its
  isolated Python 3.12 environment.
- Documented source UV/texture preservation, opt-out controls, repeated-part
  prototypes and the all-parts option, nested constraint sets, Contact rigid
  bodies and convex-hull collisions, and metadata-only up-axis overrides.
- Updated downstream texture handling, hierarchy discovery and physics review
  guidance, plus the Creo simplified-representation example and release limits.
- Updated dependency checks and converter-option forwarding tests for 0.4.
- Updated local authoring/validation to OpenUSD Exchange SDK 3.0.1 and NVIDIA
  validation/profile packages 1.23.0. Refreshed the development lock to public
  URDF converter 0.4.0 and MuJoCo converter 0.9.0. Content Agents retains its
  separate upstream environment; its SDK and renderer pins are not overwritten.
- Recorded the public dependency inventory, including the benchmark and
  optimizer tools not yet integrated into this workflow and the OVRTX 0.6
  compatibility work still needed before claiming the latest renderer support.
- Added opt-in USDZ final-export selection and documented passthrough support
  for MaterialX materials, CAD assembly constraints, and tessellation controls.
  Editable USD remains the default for the end-to-end SimReady workflow.
- Updated the CAD-to-SimReady skill version to 0.3.0.
- Added `convert-to-usd --source-units` to declare the real length unit of
  unitless sources (STL, OBJ, PLY) after conversion, and a warning-only
  physical-size plausibility check in `validate-usd-minimum`.
- Moved the Asset Validator wrappers to `usd-validation-nvidia` 1.23.0 through
  one shared resolver; the legacy `omniverse-asset-validator` runtime remains a
  fallback, and reports keep SimReady requirement codes such as `VG.002@1.0.0`.
- Delegated Material, Physics, optional Texture, and final rendering to Content
  Agents v0.6 agentic skills, with a v0.6.2 baseline accepting stable patches
  `>=0.6.2,<0.7`. Conversion, conformance, validation, and packaging stay local.
- Removed Content Agents container deployment and REST service clients. Tooling
  readiness is separate from runner authentication, the OVRTX render probe,
  material-library readiness, and the Physics runtime; there is no REST
  fallback.
- Settled source units and up axis before assignment, using asset context's
  `expected_size_m` and `resting_orientation`; ask the user when the evidence
  does not resolve them.
- Accepted Material and Physics on their native verdicts and required
  publication, simulation, and visual-review evidence; report render-count
  discrepancies as warnings instead of overriding a native pass.
- Recommended `--collision-approximation convexDecomposition` for concave
  single-mesh props with cavities or openings.
- Moved general 3D asset conversion to `usd-convert-asset` 2.0.0, accepting
  `>=2.0.0,<2.1`. Its UsdPreviewSurface output, typed per the UsdPreviewSurface
  spec, passes `omni-asset-validate`, so plain convert-and-validate requests no
  longer fail on the unresolvable 1.x MDL reference `gltf/pbr.mdl`. The wrapper
  drops the removed `--preview-surface` flag and records a warning.

### Added

- Added `convert-to-usd --source-up-axis {Y,Z}` to declare the up axis of
  unitless sources without moving coordinates, plus `--suggest-up-axis` to
  report the resting face and suggest an up axis without editing the asset.
- Added `--suggest-for-size MIN MAX` to suggest a source unit only when exactly
  one fits the expected physical-size range, without editing the asset.
- Added the `render-usd` final-render reference with an ordered checklist:
  final USD, OVRTX probe, session, render, wait, non-empty PNG, inspection, and
  handoff. Stop as `blocked` when OVRTX is unavailable.
- Recorded Content Agents v0.6.2 runtime qualification in the lock for one
  coffee-mug STL asset using the Codex ChatGPT login: Material and Physics
  accepted natively, `Prop-Robotics-Neutral@1.0.0` passed 6/6 with the
  `RB.MB.001` single-component waiver and a WeldChecker warning. The
  provider-key Codex route is unsupported on this pin.

### Fixed

- Prepared the locked validation environment before installed-skill import
  probes and put its executable directory first on `PATH`.
- Detected MuJoCo sources by scanning the XML prolog and root name without an
  XML parser, entity expansion, or DTD loading.
- Accepted `--source-units` for unitless sources even when the converter reports
  a format family such as `cad`.
- Documented the Material v0.6.2 render layout: a 4-view verification orbit
  and a 24-view turntable under `final_renders/turntable/`. Re-probe before
  launch and allow one relaunch after a readiness HTTP 502/503/504 before any
  child starts.
- Run final-render commands from the workflow output root so the session's
  allowed roots cover the final conformed USD.
- Added deterministic final fix-ups after FET conformance: apply VM.TEX.002
  colour-space rules, bind a sole physics material to colliders missing the
  PMT.001 physics binding, and write flattened crate data to a `.usd` file.
  Preserve existing `raw` opinions and report ambiguous bindings or unknown
  image bit depths without guessing.
- Rejected failed conformance helpers and missing reports; remove stale helper
  reports before each invocation so an earlier pass cannot mask a failure.
- Conversion-only preflight no longer blocks when the optional
  `usd-convert-cad` or `usd-convert-asset` guidance checkout is missing.
  Preflight reports it as `skipped`, and the wrapper uses its pinned
  Supported Formats snapshot. This lets clean, offline and `--check-only` runs
  convert.
- `simready-validate` no longer installs its runtime. Without a provisioned
  runtime it reports `BLOCKED` and names the preflight `--targets validation`
  command as its next step.
- The documented Content Agents Physics runtime check passes
  `--no-install-missing`; install the runtime only after the user approves.
- The runner authentication probe checks the Codex executable and model the
  launch will use. v0.6.2's `content-workflow-cli auth status` ignores
  `CONTENT_WORKFLOW_CODEX_EXECUTABLE` and its default model can be rejected
  under a ChatGPT login, so its failure alone no longer blocks a stage.
- A failed package creation or validation report no longer advises
  `publish-or-consume-package`; it names `fix-package-candidate`.
- The Content Agents setup notes how Ubuntu 24.04's AppArmor restriction on
  user namespaces blocks the Codex sandbox, and that it needs an approved host
  policy.
- Package creation and validation fail when a USD layer references a file that
  isn't an asset type (USD, USDZ, PNG, JPEG, EXR, M4A, MP3, WAV, MDL, TIFF, TGA
  or HDR), so a referenced credential, script or note can't pass into a
  package. A reference to MDL, TIFF, TGA or HDR stays a warning, as before.
- Package creation and validation check every USD layer in the package for
  references outside it, not only the layers the root USDs reach.

### Known Limitations

- Material, Physics, optional Texture and the final render run in the Content
  Agents v0.6.2 environment (`>=0.6.2,<0.7`). That environment pins OVRTX
  0.4.1 and OpenUSD Exchange SDK 2.x (OpenUSD 25.05). Local conversion,
  conformance and validation use Exchange SDK 3.0.1 (OpenUSD 26.08); the USD
  files they hand over stay readable by the Content Agents environment.
- OVRTX 0.6 is not qualified for this release, and USD Content Skills 0.7 is
  outside the accepted range. Support for both is planned for a follow-up
  release once USD Content Skills 0.7 is published.
- With Content Agents v0.6.2 and a ChatGPT-login Codex, the bundled Codex is
  rejected for current models, and `content-workflow-cli auth status` ignores
  `CONTENT_WORKFLOW_CODEX_EXECUTABLE`. Set that variable to a current Codex and
  use the documented runner authentication probe instead of `auth status`.
- `GSP.001` grasp vectors come from the upstream FET 005 conformance skill,
  which makes a visual grasp decision and needs an agent model that can
  inspect images. Without one, report `GSP.001` as blocked or waived, not
  passed.
- Agentic Material, Physics, Texture and final rendering run on Linux or WSL2.
  On native Windows, use conversion only; enrichment, conformance and
  validation are supported on Linux or WSL2.
- On WSL2, Content Agents v0.6.2 can't render with a local OVRTX; it needs a
  reachable remote OVRTX backend on a Linux RTX host. If that backend is
  unreachable, still starting or overloaded (connection errors, read timeouts
  or HTTP 504 during turntable renders), Material, Physics, the final render
  and packaging stop at the renderer readiness check. Run
  `usd-cli render-probe --require-engine ovrtx` before starting assignment;
  with a healthy backend, Material and Physics complete on WSL2.
- Linux aarch64 is documented but not qualified for this release. On it,
  `usd-convert-cad` rejects `.dwg`, `.dxf`, `.rvt` and `.rfa`, and
  `usd-convert-asset` converts FBX through Assimp without NURBS curves.
- A clean Robotics-Prop 4.0.0 result needs user-supplied provenance (source
  author and licence) plus semantic and material labelling that the 0.3
  workflow doesn't author; validation reports these requirements honestly.
- The pinned SimReady profile requires a UsdPreviewSurface material
  (`VM.PS.002`); MDL or MaterialX may sit beside it. The Content Agents v0.6.2
  Material workflow binds library materials without authoring a Preview
  Surface beside them, so validation reports `VM.PS.002` failures on those
  materials. This workflow reports them as found and does not author a local
  Preview Surface.
- With Content Agents v0.6.2, the Physics step's agent can intermittently be
  refused writes to its own run directory, so Physics stops without writing a
  USD. Re-run the Physics step in a fresh run directory.
- With Content Agents v0.6.2, Physics rejects the Material output of a
  textured asset: Material writes absolute texture paths, and Physics accepts
  only a self-contained input. Before Physics, make the texture paths in the
  accepted Material USD relative. This changes paths only; the material
  bindings stay the same.
- Source assets in millimetres (`metersPerUnit` 0.001, typical for STEP and
  other CAD) stop at `simready-conform-profile` for Robotics-Prop. The FET001
  Unit Repair Policy forbids root-scale normalisation and requires a
  meter-unit re-export or staged data rescaling, which 0.3.0 doesn't automate.
- Content Agents v0.6.2 library MaterialX materials use the pre-1.39 shader ID
  `ND_normalmap`, which the Asset Validator's MaterialX 1.39 registry doesn't
  recognise, so `omni-asset-validate` reports `UsdShadeShaderSdrCompliance`
  failures on assets that use those materials.
- The first OVRTX render in a fresh render session can show the wrong material
  colour; a repeat render of the unchanged USD is correct.
- With Content Agents v0.6.2, Material can replace a textured source's material
  and drop its texture even when the request doesn't ask for a new material,
  and visual review doesn't always catch it. Check textured assets' Material
  output by eye.
- With Content Agents v0.6.2, Material can swap a matte source finish for a
  glossier library material. Visual review rejects the result, so the stage
  stops without publishing a Material USD.
- With Content Agents v0.6.2 and existing material bindings preserved, Material
  can pass visual review and then fail its own output check, which names the
  assignments file but not the invalid fields. Re-run without preserving
  bindings.
- With Content Agents v0.6.2, an orbit review render can move a camera authored
  in the asset in the live render session. Don't save the session over the
  asset after review renders; keep the accepted Material USD.
- On native Windows on Arm, conversion preflight gives wheel-install advice
  instead of saying the platform is unsupported. Use the x64 Python under
  emulation for conversion.
- `usd-validation-nvidia` can stop while writing its JSON report when a SimReady
  Foundation rule reports a finding. The default 0.3 validation route doesn't
  use that export.
- Stage scripts resolve tools from the preflight manifest first, then from
  `PATH`. The MuJoCo and URDF converters currently use only `PATH`; their
  discovery follow-up remains planned for 0.4.

### Migration Notes

- Install and invoke `usd-convert-cad` 0.3.0 as a wheel and expose its isolated
  Python 3.12 interpreter through `USD_CONVERT_CAD_PYTHON`.
- Replace deployed Content Agents services and REST clients with the v0.6
  agentic tooling. Use `--skip-content-agents` only when no assignment, Texture,
  or rendering is requested.
- The conform router now writes its output to `final/<asset>/<asset>.usd`
  under its output directory. Use the reported `output_usd_path` downstream.
- Reinstall the asset converter as `usd-convert-asset>=2.0.0,<2.1` in Python
  3.12.4 or later. 2.0 rejects `--import-gltf-mdl-extension` and no longer
  authors MDL materials.

### Test Scope

- Agent runs for this release did not exercise native-Windows routes. Windows
  conversion is covered by the scripted conversion matrix, which passed for all
  10 inputs.

## 0.2.0

This release improves the reliability, portability, dependency management, and
security-scanner compatibility of the `omniverse-cad-to-simready` workflow.

### Added

- Configurable Content Agents deployment for NVIDIA, OpenAI-compatible,
  Anthropic, and Google/Gemini model providers.
- Deterministic upstream dependency pins and a checked-in tested-version lock
  file for conversion, validation, rendering, and Content Agents integrations.
- Expanded preflight reporting, runtime validation, and evaluation coverage.
- An audited SkillSpector baseline using exact fingerprints for reviewed false
  positives. New or changed findings continue to fail closed.

### Changed

- Migrated CAD conversion to the self-contained `usd-convert-cad` 0.2.0 wheel
  in an isolated Python 3.12 environment.
- Simplified the top-level workflow router while preserving detailed
  stage-specific guidance in nested references.
- Improved conversion-only routing so Content Agents deployment is skipped when
  material and physics assignment are not requested.
- Updated the CAD-to-SimReady skill and skill-card version to 0.2.0.

### Fixed

- Hardened credential environment-variable validation, forwarding, redaction,
  and generated configuration references.
- Improved reuse and validation of existing Content Agents endpoints, including
  local Docker host translation.
- Rejected missing, blank, or uniform render and thumbnail outputs instead of
  accepting them as successful inspections.
- Correctly counted geometry represented through USD instance proxies.
- Improved SimReady validation, optimizer recovery, dependency checks, and
  actionable error reporting.

### Migration Notes

- Use Python 3.12 for the workflow and its managed environments.
- Install and invoke `usd-convert-cad` 0.2.0 as a wheel. The previous KAT/Kit
  fallback is no longer supported.
- Treat `upstream-versions.lock.json` as the tested dependency source of truth;
  preflight blocks on incompatible direct or transitive package pins.
