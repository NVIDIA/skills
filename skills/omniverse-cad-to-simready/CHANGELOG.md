# CAD-to-SimReady Changelog

## 0.3.0

See the [recovery guide](references/recovery-0.3.md) for unit checks, sign-in
failures, red turntable renders, texture and scale review, and package
inspection. The optional provider diagnostic is outside the supported
workflow. Default ChatGPT sign-in can still fail.

### Changed

- Content Agents setup is a manual step. If its entry points are missing,
  preflight now stops even with `--install`. Have the operator complete the
  pinned Quickstart on Linux or WSL2, then rerun preflight with `--check-only`.
- For an explicitly approved custom-provider diagnostic, follow the
  [isolated setup](references/recovery-0.3.md#1-prepare-isolated-access).
  Skip standalone `content-workflow-cli auth status`. It can ignore the
  selected provider while using an existing API-key login.
- The Material handoff requests preservation, but existing bindings can change.
  Check textures and surface finish on the reopened USD before Physics.
- SimReady validation requires a trusted, ready preflight launcher. The
  generic validator uses its separate environment even when preflight is
  optional. Profile reports list the available released versions.
- The minimal unit repair writes a separate copy by default. Only use
  `--in-place --force` to confirm overwriting a source you have backed up.
- Final layout repair credit requires rechecking the failed NP.005 rule on
  the exported USD under the same profile.
- Conversion distinguishes ordinary ZIP archives from USDZ packages, checks
  the asset converter version and rejects empty mesh results before replacing
  a prior USD. A failed conversion now points to recovery.
- Assembly keeps identical layer files separate when their relative textures
  differ. Package checks reject paths differing only by case. A failed first
  assembly moves incomplete output out of the delivery folder for retry.
- Preflight reports stalled Git transfers and identifies the affected runtime
  when a recorded path disappears.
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

- On native Windows, conversion-only requests stop after conversion. Use a
  supported assignment host for further stages. For a Physics-only request
  on an existing USD, start with the parent skill and keep that USD as input.
- Required preflight now identifies the missing runtime or checkout when a
  previously ready manifest is stale. Check readiness again before retrying.
- Final flattening removes generated source-path documentation. Inspect other metadata separately. The local bill of
  materials uses a relative root. Inspect user-authored metadata and paths
  before sharing the package.
- Package assembly keeps relative layer references, texture tiles and local
  MDL imports and literal local texture resources together when the package moves. Texture filenames with brackets
  and distinct non-ASCII asset names are preserved.
- Assembly protects the last complete output during an interrupted overwrite.
  After the previous process exits, retry with `--overwrite` or use a fresh output root.
- Package creation rejects duplicate roots, absolute paths and unanchored
  references. MDL, TIFF, TGA and HDR dependencies still produce portability
  warnings. Other unsupported dependencies block packaging.
  It checks package contents before writing metadata or calling WRAPP, even
  when optional validation is skipped. Put reports outside the package.
  If the package folder contains unrelated files, assemble again in a clean folder.
- Invalid package identifiers and malformed digests produce actionable
  failures. The local preflight receipt covers local checks only. Run the
  native validator before claiming profile conformance.
- Validation distinguishes missing inputs from unreadable USDs and records
  skipped checks. For unitless inputs, conversion reports the output stage
  unit and axis when available. Confirm the scale or pass `--source-units`.
- CAD setup detects unsupported native Windows Arm64 hosts before suggesting
  installation. Use Windows x86-64 or Linux x86-64 for CAD conversion. Windows
  setup instructions use PowerShell. Installation still requires approval.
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
- The runner probe checks the selected executable and model. A successful
  probe alone cannot establish that Material or Physics can start.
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

- **7224022, 7258810**. Content Agents 0.6.2 can reject ChatGPT sign-in.
  Codex 0.175.0 can fail on `network_proxy`. Bundled Codex 0.147.0 can contact
  `chatgpt.com` and `ab.chatgpt.com` even with a custom provider. For an
  approved diagnostic use an isolated environment with a fresh `CODEX_HOME`,
  no saved login and outbound access restricted to the approved service.
  Skip standalone `auth status`. Select an OpenAI-compatible provider via
  `--codex-responses-url` and `--codex-api-key-env` following the recovery
  guide. If isolation or readiness fails, keep only the conversion.
- **7225023, 979555**. If check-only preflight blocks, match its reported pin
  and rerun. On Ubuntu 24.04 ask the administrator for a sandbox-compatible
  host or approved policy. Do not disable AppArmor or retry a denied launch.
- **7231350, Windows long paths and `_tf`**. For OBJ use the Python 3.12
  interpreter indicated by the PowerShell hint. Keep the workspace short
  (for example `C:\cad`). If the OpenUSD DLL fails to load, use the pinned
  environment in native Linux or WSL2. Windows supports conversion only.
- **7258807, 7261011, READONLY-OUT**. Use a fresh writable directory for the
  conversion and both reports. On a write error inspect stdout and rerun.
  **7224027, 7261014**. Install the dedicated validation environment.
  If Foundation rules truncate validator JSON, run the generic validator
  separately and use `simready-validate` for Foundation. Do not accept a
  partial report.
- **UN.007, 7258809**. Check `metersPerUnit` and a known dimension after
  glTF, GLB or STEP conversion. At 0.01, re-export in metres or follow
  FET001 to rescale geometry before retrying Robotics-Prop. Changing only
  the unit declaration changes physical size. A blocked run stops before
  final fix-ups.
- **KF-1, 7231474**. Material can overwrite protected converter bindings.
  Preserve a separate copy. Compare each mesh and subset binding, texture
  and finish against that copy before Physics. On any unapproved change,
  discard the new output and resume from the original. If routing skips
  Physics, request Physics explicitly on the accepted USD and check its report.
- **7231912, 7261013**. Material may publish absolute texture paths.
  Use the recovery guide's texture relocation procedure before Physics.
  Keep the referenced files with the USD and reopen the copy after moving it.
- **7232242**. Stock MaterialX can fail VM.PS.002 or a normal-map check.
  Supply a validated UsdPreviewSurface fallback, verify normal maps and
  rerun the profile. Stop if the surface cannot be validated.
- **7231149, 7229702**. For a red or empty view, reopen the accepted USD in
  a fresh OVRTX session. Frame the subject with a separate review camera.
  Inspect every selected image and never save an orbit pose over Camera0.
- **7258808, 7261010, 979402**. A visible low-contrast part can look like
  a studio backdrop. `inspect_png` warns on suspected backdrops. Uniform
  frames and zero alpha coverage block. Blank-image detection for supplied
  thumbnails relies on visual confirmation. Inspect every thumbnail before
  packaging. Record `--thumbnail-review visible` only if the subject is
  present in every image. Use `empty` to record failure and rerender.
- **7259335, 979354**. Keep literal local MDL `texture_2d` image files
  beside their modules. Check the moved package with the MDL compiler.
  Stop on C298 and restore missing resources. Remove unreferenced sidecars
  from staging. AA.002 warns about them and the separate package inventory
  check still blocks unrelated files.
- **7206943, 7261012, 7227986**. Inspect USD documentation and user metadata
  for source paths before sharing. Keep local reports private. After an
  interrupted assembly, wait for the writer to exit, preserve the previous
  deliverable and retry with `--overwrite` or a fresh output root.

- Material, Physics, optional Texture and the final render run in the Content
  Agents v0.6.2 environment (`>=0.6.2,<0.7`). That environment pins OVRTX
  0.4.1 and OpenUSD Exchange SDK 2.x (OpenUSD 25.05). Local conversion,
  conformance and validation use Exchange SDK 3.0.1 (OpenUSD 26.08); the USD
  files they hand over stay readable by the Content Agents environment.
- OVRTX 0.6 is not qualified for this release, and USD Content Skills 0.7 is
  outside the accepted range. Support for both is planned for a follow-up
  release once USD Content Skills 0.7 is published.
- With Content Agents v0.6.2, the bundled Codex can reject current models
  with ChatGPT login. A different executable can pass its own probe and
  still fail at launch. Follow the [runner checks](references/content-agents/agentic.md)
  and verify Material and Physics separately. If either launch fails, stop
  assignment and retain the last accepted USD. For conversion alone, use
  `--skip-content-agents` with no assignment, Texture or rendering requests.
- Before combining assets, compare known dimensions with the converted USD,
  including glTF and GLB inputs. If scale or orientation differs, correct
  the source export and reconvert before assignment or simulation.
- `GSP.001` grasp vectors come from the upstream FET 005 conformance skill,
  which makes a visual grasp decision and needs an agent model that can
  inspect images. Without one, report `GSP.001` as blocked or waived, not
  passed.
- Agentic Material, Physics, Texture and final rendering run on Linux or WSL2.
  On native Windows, use conversion only; enrichment, conformance and
  validation are supported on Linux or WSL2.
- A GLB or glTF input can yield a centimetre-scale USD and stop Robotics-Prop
  conformance. Re-export in metres if feasible. Do not override the units
  of GLB or glTF with flags meant for unitless sources.
- If the turntable is red or differs from verification views, inspect the
  actual bindings and rerender the same USD from the same angle in a fresh
  OVRTX session. Withhold the result if the discrepancy persists.
- Texture `apply-provided` can fail when a material is instanceable. Stop
  the optional step and retain the last accepted USD. There is no verified
  repair for this case in 0.3.0.
- On WSL2, Content Agents v0.6.2 can't render with a local OVRTX; it needs a
  reachable remote OVRTX backend on a Linux RTX host. If that backend is
  unreachable, still starting or overloaded (connection errors, read timeouts
  or HTTP 504 during turntable renders), Material, Physics, the final render
  and packaging stop at the renderer readiness check. Run
  `usd-cli render-probe --require-engine ovrtx` before starting assignment.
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
- Material can change a matte finish to glossy even when visual review
  passes. Compare the source and output under the same lighting before
  accepting the result. Stop before Physics if the finish changed.
- With Content Agents v0.6.2 and existing material bindings preserved, Material
  can pass visual review and then fail its own output check, which names the
  assignments file without identifying the invalid fields. Keep the input USD.
  Follow the [Material decision instructions](references/content-agents/references/content-workflow-material/README.md#preserve-the-source-look)
  and retry in a fresh directory. Stop if the native check still fails.
- With Content Agents v0.6.2, an orbit review render can move a camera authored
  in the asset in the live render session. Don't save the session over the
  asset after review renders; keep the accepted Material USD.
- For URDF inputs, confirm that `urdf_usd_converter --help` starts in the
  selected environment before conversion. If startup fails, keep the original
  URDF and meshes together and report conversion as blocked.
- `usd-validation-nvidia` can stop while writing its JSON report when a SimReady
  Foundation rule reports a finding. The default 0.3 validation route doesn't
  use that export.
- Stage scripts resolve tools from the preflight manifest first, then from
  `PATH`. The MuJoCo and URDF converters currently use only `PATH`; their
  discovery follow-up remains planned for 0.4.

### Migration Notes

- Install and invoke `usd-convert-cad>=0.4.0,<0.5` as a wheel and expose its isolated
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
