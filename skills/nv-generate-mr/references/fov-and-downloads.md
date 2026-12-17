# FOV And Downloads

Use this reference when choosing NV-Generate-CTMR body MR image-only settings.

## Field Of View

FOV is `dim * spacing` in millimeters. The upstream model validates broad
shape/spacing bounds, but quality is best near training-like FOVs.

Recommended body MR target:

| Target | `dim` | `spacing` |
|---|---:|---:|
| Body MR smoke/default | `[128, 256, 256]` | `[1.25, 1.0, 1.0]` |

Wrapper validation additionally keeps total voxels at or below
`512 * 512 * 128`, requires each dimension to be a multiple of 32, and requires
positive spacing.

## Model files

Select the two body MR weights listed in `runtime.external_assets` in
[the manifest](../skill_manifest.yaml). The setup command there selects
`rflow-mr` and requests model files only. ControlNet, the CT mask database,
and paired masks belong to other workflows. See
[Prepare a GPU host](../SKILL.md#prepare-a-gpu-host) for dependencies,
download locations, and the prepared-host run command.
