# Assemble Package Source

## When to Use

Use this reference after SimReady conformance and final rendering, before
`nv-core-package-sample`. It builds the clean package source directory described
by the package-output RFC:

```text
pipeline workspace
-> final conformed USD + thumbnail
-> deliverable/{asset_name}/simready_usd/
-> nv-core-package-sample
```

This reference does not create package metadata. It prepares the self-contained
`deliverable/` source folder that packaging consumes.

## Inputs

Collect:

| Input | Requirement |
|---|---|
| `final_usd` | Required final conformed `.usd`, `.usda`, or `.usdc` layer. |
| `output_root` | Required workflow output root. The script creates `deliverable/` and writes the default report under `pipeline/`. |
| `asset_name` | Optional package asset name. If omitted, derive it from `final_usd`. Normalize to lowercase underscores. |
| `thumbnail` | Required final render PNG from `render-usd`. |

## Instructions

1. Confirm `final_usd` and `thumbnail` exist.
2. Inspect the thumbnail pixels and stop before writing anything when it is
   blank, uniform, a smooth low-contrast backdrop or unavailable for
   inspection. Verify that the foreground asset is visible. This stage fails
   closed; the `--no-fail-on-uniform` diagnostic opt-out on
   `render-usd` has no equivalent here because every thumbnail
   assembled here ships inside the deliverable.
3. Create `{output_root}/deliverable/{asset_name}/simready_usd/`.
4. Copy `final_usd` to the canonical root USD path:
   `simready_usd/sm_{asset_name}_01.usd`.
5. Inspect USD layers and authored asset paths with OpenUSD APIs.
6. Copy local USD layer dependencies, textures, MDL files, and sidecar assets
   into `deliverable/{asset_name}/simready_usd/`.
   Resolve `.::` imports beside the importing MDL file. For custom `::`
   imports, keep the module tree beside the entry MDL file. Missing custom
   imports block assembly. Assembly does not search system MDL directories.
   USDZ members must resolve inside the same archive. Nested USDZ archives
   are unsupported. Check the moved asset in the target renderer before delivery.
7. Rewrite package-local asset paths in copied USD layers.
8. Copy the thumbnail to
   `simready_usd/.thumbs/256x256/{root_usd_filename}.png`.
9. Run a self-containment check over USD composition dependencies and authored
   `Sdf.AssetPath` values.
10. Preserve recognized SimReady provenance beside the renamed root USD.
    Use a regular, unlinked JSON sidecar with FET_000_CORE or SR.004 fields.
    Assembly skips unrelated JSON and reports a warning. Inspect the result
    before handoff. Keep only approved source assets in the input folder.
11. Rerun the selected native asset profile on the assembled `root_usd_path`;
    assembly success and package validation do not establish asset-profile conformance.
12. Write a JSON assembly report; pass its `deliverable_root` and
    `root_usd_relative_path` to packaging.

Do not pass the workflow output root to `nv-core-package-sample`. Pass
`{output_root}/deliverable/{asset_name}` with root USD
`simready_usd/sm_{asset_name}_01.usd`.

## CLI Pattern

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/assemble-package-source/scripts/run.py \
  /path/to/output_root/pipeline/04_conform/fet005_grasp/output.usd \
  /path/to/output_root \
  --asset-name coffee_mug \
  --thumbnail /path/to/output_root/pipeline/06_render/thumbnail.png \
  --report /path/to/output_root/pipeline/assembly-report.json
```

Then package the clean source:

```bash
# Inspect all thumbnails first. Use visible only if each shows the intended subject.
python3 /path/to/skills/omniverse-cad-to-simready/references/nv-core-package-sample/scripts/run.py \
  --thumbnail-review visible \
  /path/to/output_root/deliverable/coffee_mug \
  --name coffee_mug \
  --version 1.0.0 \
  --license LicenseRef-Proprietary \
  --root-usd simready_usd/sm_coffee_mug_01.usd \
  --report /path/to/output_root/pipeline/07_package/package-create.json
```

## Output Format

Use a dedicated report file outside the deliverable, separate from the input
USD, its dependencies and the thumbnail. If the USD cannot be parsed or its
dependencies cannot be inspected, assembly can write a new `.json` report in
an existing unlinked directory outside both `pipeline/` and `deliverable/`.
Existing files are preserved on these failures. Read the failure from standard output if the destination is unsafe.

Assembly and final conformance remove layer documentation lines containing
absolute filesystem paths on the delivered copies. Inspect other metadata
and file contents before sharing.
A previous report may still exist. Check the current exit code before use.
If assembly fails after copying begins, inspect the reported incomplete
folder under `pipeline/`. A failed overwrite restores the previous deliverable.
Fix the inputs before retrying. Keep layer files separate even when their
contents match, since relative paths can resolve to different textures.
Choose names that remain distinct on case-insensitive filesystems. Both
package creation and validation reject paths that collide after case folding.

The report includes:

- `skill`
- `operation`
- `passed`
- `status`
- `asset_name`
- `output_root`
- `deliverable_root`
- `root_usd_path`
- `root_usd_relative_path`
- `thumbnail_path`
- `thumbnail_inspection`
- `copied_files`
- `rewritten_paths`
- `checks`
- `warnings`
- `errors`
- `next_step`

## Pass/Fail Policy

Fail when:

- the final USD or thumbnail is missing
- the destination contains files or subdirectories, even if the root USD is
  missing. Choose an empty destination or use `--overwrite` only after
  confirming the existing deliverable can be replaced
- an overwrite would replace its own inputs. Use the original pipeline inputs
- the thumbnail is blank or uniform by pixel inspection
- thumbnail pixel inspection is unavailable, for example when Pillow is missing
- OpenUSD cannot open the final assembled root USD
- a local authored asset path is missing or resolves outside the input asset folder (or the workflow's `pipeline/` directory for staged outputs); stage approved layers and textures together before assembly
- an authored dependency resolves outside `deliverable/`
- a referenced file is missing after assembly

Warn when:

- a URI-style dependency such as `omniverse://`, `http://`, or `https://` is
  encountered and left for a future resolver-specific workflow
- an existing deliverable is overwritten with `--overwrite`; never use it while
  the final USD, thumbnail or a dependency is inside that `deliverable/`.
  Assemble from `pipeline/` outputs instead

## Next Steps

Run `nv-core-package-sample` on `{output_root}/deliverable/{asset_name}` with
`--root-usd simready_usd/sm_{asset_name}_01.usd`, then run
`nv-core-package-sample-validation` on the generated package definition.
