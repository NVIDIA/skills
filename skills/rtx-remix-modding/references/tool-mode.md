# Driving Remix with the direct tools

Recipes for using the Remix MCP tools. Follow the prerequisites and save/readback requirements in [SKILL.md](../SKILL.md).

## `add_asset_reference`

Add an asset reference (USD/MDL) onto an existing prim.

Attach an asset reference to "<prim_path>".

1. `remix_append_prim_reference_file_path` prim_path="<prim_path>", asset_file_path="<asset_path>". (Skip prim-existence checks — the append surfaces errors.)
2. `remix_get_prim_reference_file_paths` prim_path=<the `ref_` prim the result's reference_paths names>; confirm the new reference is present. The prim you appended to does not list it.

## `import_asset`

Import model or texture files before using them in a project.

1. Open a local project. Use absolute paths with `remix_import_assets`. One request can mix models and textures:
   - Model item: `{"asset_type": "model", "path": "<absolute model path>"}`.
   - Texture item: `{"asset_type": "texture", "path": "<absolute texture path>", "texture_type": "DIFFUSE"}`.

   Put these items in the `items` list. Each texture requires `texture_type`.
   If neither the user nor the texture input it replaces gives a texture's type, ask the user and end the turn. Do not
   guess.

   Use these options only if the user asks for them or a recipe here sets them. Otherwise, omit the optional fields and
   use literal texture paths.

   - `output_directory` applies to the full request. Use an absolute path inside the project, but not in `deps`.
     The default is `assets/ingested`.
   - For a model, `skip_operations` accepts `scale_normalization` and `root_wrapping`.
     Skip `scale_normalization` to keep the geometry scale. Skip `root_wrapping` only if the model has a valid default prim.
   - For a model, `replace_udim_textures_by_empty` defaults to `true` and writes empty shader inputs for UDIM textures.
     Set it to `false` to reference the published tiles with a `<UDIM>` pattern.
   - A texture path can contain `<UDIM>`. The pattern must match at least one readable tile.
     Each output's `udim_tiles` lists all its published tile paths in sequence order. The list is empty for other files.

   The response gives each file's `input_path`, `graph_id`, `job_ids` and `output_job_id`.
2. Read each `output_job_id` with `remix_get_job` and no wait. Follow the state rules in [Job queue](../SKILL.md#job-queue).
   Add `wait_seconds` only while execution or automatic Apply can still change.
3. Report the validated publications for an import-only request. Do not save a layer.

## `replace_model_asset`

Swap the currently-selected 3D model in the viewport with an ingested asset.

Swap the selected model with an ingested asset.

1. Use a known validated publication or the exact path the user gives. Otherwise, search
   `remix_get_available_ingested_assets` with `asset_type="models"`. The list covers only `assets/ingested`.
2. Use `remix_get_prim_paths` with `selection=true` and `prim_types=["models"]` if you still need the target model.
3. If the asset or target is still unknown, ask the user to identify it. If several match, ask the user to choose.
4. `remix_get_model_instances` prim_path=<resolved model path>; keep the count. Count first: after the replace, that path no longer exists.
5. Call `remix_replace_prim_reference_file_path` with the resolved model and asset paths. Do not set `force`.
   The tool checks the exact file, including files outside the default directory. Import the file only if the tool
   says it must be ingested. Then use the validated output path.
6. `remix_get_prim_reference_file_paths` prim_path=<the `ref_` prim the result's reference_paths names>; confirm the new reference is present, and tell the user how many instances step 4 counted.

## `find_tagged_prims`

Find the prims a tag holds when the user's words could name one ("the crates", "everything tagged props").

1. `remix_list_tags`, and match a name in `tag_names` to the user's words. When none matches, say which tags exist and ask.
2. `remix_list_prims_for_tag` tag_name="<the matching tag>", reading `prim_paths`.
3. Before writing to those prims, reply with them (or how many, past ten) and ask, as SKILL.md says for any group.

## `tag_prims`

Put prims in a tag, making the tag first when it does not exist.

1. `remix_list_tags`. If "<tag_name>" is not in `tag_names`: `remix_create_tag` tag_name="<tag_name>", and use the
   name it returns.
2. `remix_assign_prims_to_tag` tag_name="<tag_name>", prim_paths=["<prim_path>", ...], every prim in one call.
   Confirm each prim is in the `prim_paths` list it returns.
3. `remix_get_loaded_project`, then `remix_save_layer` layer_id=<its layer_id>: tags are kept in the project file,
   not the edit target.

## `change_lights`

Change properties of several lights, such as making them all dimmer.

1. `remix_list_lights`, with prim_path="<a model, an instance, or one of the game's lights>" to narrow it. An
   instance path lists the lights of its model. Each entry holds the
   values the game uses, a game light's own values included, and `source`: `game`, `asset` or `project`.
2. More than one light the user did not name one by one is a group: reply with each light and its new value (or how
   many lights of each type would change, past ten), and ask, as SKILL.md says.
3. `remix_set_light_properties` lights=[{"light_path": "<path>", "<property>": <new value>}, ...], every light in one
   call. Compute each new value from the one step 1 listed for that light, and give each entry only what changes.
   Confirm the new values in the `lights` it returns.
   A `light_path` inside an instance acts on the same light in its model, and the reply gives the model path.

## `add_lights`

Add lights inside models or game lights.

1. A light starts at its parent's origin: for a spot, follow `place_light` instead. A distant light goes only inside
   one of the game's lights.
2. `remix_create_lights` lights=[{"parent_path": "<a model, /RootNode/meshes/mesh_<HASH16>, an instance or a prim in
   one, or a game light path>", "light_type": "SphereLight", ...}, ...], every requested light in one call. An
   instance parent puts the light in the same prim of its model, and the reply gives that model light path. Use
   SphereLight unless the user names another type, and pass only the properties to set over the Remix window's
   defaults. One bad entry creates none.
3. Only for model or instance parents, `remix_get_model_instances` prim_path=<the parent>, and tell the user how many
   instances show the light. Do not count instances for a game-light parent.

## `delete_lights`

Delete only lights the project added.

1. `remix_list_lights`. Keep only entries whose `source` is `project`; for a `game` or `asset` light, offer to turn
   it off with intensity 0 using `remix_set_light_properties` instead.
2. "The lights I added" is a group the user did not name one by one: reply with their `light_path` values (or how
   many, past ten) and ask the user to confirm before deleting, as SKILL.md says.
3. `remix_delete_lights` light_paths=["<confirmed path>", ...], every confirmed light in one call. It returns the
   layers it changed, every layer that defined the lights: save each with `remix_save_layer`.

## `move_prims`

Move, turn or resize an object the game draws.

1. `remix_get_stage_units`: one meter is 1 / `meters_per_unit` units, and `up_axis` is up.
2. When the user names the object, use the path they named or that you found for it, and skip the selection. If you
   have no path for the object the user named, use the selection, and say in the reply that you used the selected
   object. Otherwise `remix_get_prim_paths` selection=true, extended_selection=false returns the exact selected paths.
   Keep a selected child prim's full path, so only that part moves. With nothing or several objects selected, nothing
   has changed yet: ask which one the user means, or ask them to select it. A path in a model (`/RootNode/meshes/...`),
   such as the `ref_` prim a replace names or the `light_path` the light tools return, cannot be moved: before step 3,
   `remix_get_model_instances` prim_path="<that path>" returns the same prim in each instance. Use the one under the
   instance the user picked, so keep that `instance_path` from before a replace. If you do not know it and several are
   returned, ask which one, because each instance can be turned differently.
3. `remix_get_prim_xform` prim_path="<selected prim>" reads its `translate`, `rotate` and `scale`, its
   `world_position`, its `world_bounds`, and the `instance_path` and `model_path` it is in. When `model_path` is null,
   as for a game light, go to step 4. For a whole object, `remix_get_layers` layer_types=["capture"] lists the capture
   layers, and `remix_get_prim_reference_file_paths` prim_path="<model_path>" absolute_paths=true lists the references
   the model itself holds. If it holds more than one, or one whose layer is not a capture layer, nothing has changed:
   tell the user that a replacement would drop or change it, and stop. If it holds one from a capture layer, it is
   captured: without asking, note the `layer_id` of `remix_get_loaded_project`, `remix_import_assets` that file with
   `skip_operations=["scale_normalization"]`, and follow the job. If the same project is still open and the model still
   holds only that reference, `remix_replace_prim_reference_file_path` prim_path="<model_path>"
   asset_file_path="<output_files[0].path>"; otherwise stop. Then `remix_get_prim_reference_file_paths`
   prim_path="<instance_path>" include_children=true: each holder other than the instance is a target, as returned.
   `remix_get_prim_xform` on each target.
4. `remix_set_prim_xform` prim_path="<selected prim>", or each target of a whole object. For a world move ("up 1 m"),
   add the offset to `world_position` and send it as `translate` with world_space=true. To turn or resize, send
   `rotate` (degrees) or `scale` (factors): both are the prim's own values and replace the ones read, so twice as big
   is the read `scale` times 2. A turn with no axis named is about the up axis.
5. The tool refuses an instance root, an asset path and a captured mesh, as the viewport does. Relay the refusal. Do
   not move another prim to work around it. If a write fails after a replacement, say which targets changed and that
   the model stays replaced.
6. When the reply's `instance_path` is null, as for a game light, the move is done. Otherwise the tool wrote the
   prim in the model, so every instance of it changes: `remix_get_model_instances` prim_path="<model_path>", and
   tell the user how many instances changed. After an import, say in the reply that you imported the model, that the
   copy keeps the captured material, so edits to that game material and categories or tags on the captured mesh no
   longer reach it, and that undoing your change and then one more Undo restores the captured model.

## `place_light`

Put a new light above an object.

1. `remix_get_stage_units`. When the user names the object, use the path they named or that you found for it. If you
   have no path for it, use the selection, and say in the reply that you used the selected object. Otherwise
   `remix_get_prim_paths` selection=true, extended_selection=false, and ask when nothing or several objects are
   selected.
2. `remix_get_prim_xform` prim_path="<the object>" gives its `instance_path`. Ask when it is null.
3. `remix_get_prim_xform` prim_path="<instance_path>": the spot is the center of `world_bounds` on the two other axes,
   and `world_bounds.maximum` plus the height asked for on the up axis.
4. `remix_create_lights` lights=[{"parent_path": "<instance_path>", "light_type": "<the type asked for, else
   SphereLight>"}], with any other property asked for. The light goes into the model, and the reply gives the model
   light path and its `instance_light_path` in the instance.
5. `remix_set_prim_xform` prim_path="<the new light's instance_light_path>", translate=[<the spot>], world_space=true.
6. `remix_get_model_instances` prim_path="<instance_path>", and tell the user that the light shows at every instance,
   and how many there are.

## `change_material`

Change an input of an object's material, such as its color, its roughness or a texture. For a part ("this part", a
selected sub-mesh), use the exact selection: `remix_get_prim_paths` selection=true, extended_selection=false. For the
whole object, `remix_get_prim_xform` on the part gives its `instance_path`; when it is null, or refused because the
part has no transform, ask which object the user means, never change the part instead. When the user names a
material itself, read and write it directly: other objects may draw with it, so say so and ask first; no tool gives
its instance count.

1. `remix_get_prim_materials` on the object or part, and `remix_get_model_instances` on the same path: tell the user
   how many instances of the model show the change. A material with `source` `game` is shared by every object the
   game drew with that texture, and those change too: say so. An object with no material gets one first
   (`own_material_or_glass`).
2. `remix_get_material_inputs` on each material's `prim_path`, with `search` set to the user's words and `textures`
   true for a texture: pick the input by its name, `label` and `description`. It has no effect when its `enable_if` is
   false for the current values, or when its `overridden_by` names the texture input that replaces it: tell the user,
   and change the input it depends on only if they agree.
3. Before `remix_set_material_inputs`, name each material and input by its label and ask, unless `materials` is only
   the object's `own_material` and the value is not `""`, which clears a texture. It returns no data: read the inputs
   back with `remix_get_material_inputs`.

## `own_material_or_glass`

Give a replacement part a material of its own, opaque or glass, which every instance of its model shows, or make a
captured object glass.

1. `remix_get_prim_materials` on the replacement's `ref_` child or a mesh below it. When it returns `covered_by`, that
   parent's own material covers the part, so one of the part's own would not show: do not create one; tell the user,
   and offer to change the parent's material (`change_material`) or to work on the parent.
2. When its `own_material` already has the wanted `translucent`, create nothing, so its edits stay, and say so.
   Otherwise creating one replaces it, with its edits: tell the user first and ask.
3. `remix_create_prim_material` on the same prim, translucent=true for glass and false for opaque; it refuses the
   instance and the model root. Read it back with `remix_get_prim_materials`, and tell the user how many instances of
   the model show it (`remix_get_model_instances` on the same path). `remix_remove_prim_material` on the same prim
   takes its own material off.
4. A captured object cannot get a material of its own until its model is replaced (`replace_model_asset`): say so,
   and offer that or the shared change. To make it glass, list its materials with `remix_get_prim_materials`; name
   those with `source` `game` and `translucent` false, say that each changes every object that shares it, and ask.
   Then `remix_set_material_type` translucent=true on each of those paths, and read them back with
   `remix_get_prim_materials`. Do not use it on a replaced model's instance or model root. Relay a refusal with the
   remedy it names.

## `replace_texture`

For an imported texture, read `udim_tiles` and `texture_type` before an edit. If `udim_tiles` is not empty, the
binding needs the full sequence, not `path` alone. `remix_set_material_inputs` requires an existing file and cannot
bind a `<UDIM>` pattern. Explain this limit. Do not replace the binding with the first tile.

For a texture without tiles, follow `change_material` with the validated path. If `texture_type` is `NORMAL_OTH`,
read the shader's normal encoding with `remix_get_material_inputs`. If necessary, set the encoding and the texture
in one `remix_set_material_inputs` call. Use the returned `property_path` and the octahedral value that the shader
supports (`0` for the Remix `inputs:encoding` input). If the shader does not expose a compatible encoding, explain
the limit before any edit. After the edit, verify the path and the encoding.

## `clear_texture`

Take a texture off a material, once the user agrees.

1. `remix_get_material_inputs` on the material with `textures` true: the texture input's `property_path` and `value`.
2. Clearing it changes every object drawn with that material: name the material and texture, ask, and end the turn.
3. Once the user agrees, `remix_set_material_inputs` with `""` for that input, then read it back. To set another
   texture instead, use `replace_texture`.

## `focus_in_viewport`

Show prims to the user in the Remix window's viewport.

1. `remix_focus_in_viewport` prim_paths=["<instance path>", ...]. Pass an object's instances under
   `/RootNode/instances`, which stand where the game draws it (its model under `/RootNode/meshes` is hidden in the
   viewport), and a game light by its own path under `/RootNode/lights`. For a path in a model, such as the
   `light_path` the light tools return or a replace's `ref_` prim, pass that prim in each instance:
   `remix_get_model_instances` prim_path="<that path>" returns them. To show the selection, read it with
   `remix_get_prim_paths` selection=true, extended_selection=false: the extended selection adds models and materials,
   which are refused.
2. When it answers that nothing was framed, tell the user what it says.

## `run_comfyui_workflow`

Run an exported ComfyUI workflow on selected objects through the shared job queue.

1. `remix_comfyui_list_workflows` reads the server's workflows. Each entry gives `name`, `source_type`, display name,
   description, queue support and its reason, inputs and outputs. Each input lists its port ID, name, type,
   `description`, `default` (resolver and parameters from the active preset), and `resolvers`.
   Each resolver option gives its `label`, `description`, `parameters` (names, types, choices if any, and defaults),
   `requires`, `stage_wide`, and `unavailable_reason` if unavailable.
   If the server reports `unavailable` and the Comfy MCP server is connected, start ComfyUI with its `launch_comfyui`
   tool, then list again. Otherwise relay its hint. You cannot build workflows.
   The ComfyUI window's saved workflow is refused. Ask for **Export Workflow for RTX Remix** instead.
2. Match the user's workflow to that list. If both sources hold its name, ask the user to choose `source_type`.
3. Read the exact selection with `remix_get_prim_paths`, `selection=true`, and `extended_selection=false`.
   Omit `prim_types`. Keep each full path, including selected child paths.
   Use the output checks below to determine the scope. Confirm a group the user did not name one by one.
   A `stage_wide` resolver ignores `prim_paths`. Check the preset defaults too. For a selection, use only options
   that are not stage-wide. For a whole-stage request, describe the scope and ask the user to confirm first.
   If Apply will edit the stage, verify the edit target with `remix_get_edit_target_layer` before submission.
   Keep that `layer_id` with the job IDs.
4. `remix_comfyui_run_workflow` name="<listed name>", prim_paths=[<confirmed paths>],
   inputs={"<port id or unique input name>": {"resolver": "<listed label>", "parameters": {"<name>": <value>}}}
   submits the jobs. Add `source_type` when needed.
   Use only listed labels and parameter names. Use a listed choice if the parameter has choices.
   Do not select an option with `unavailable_reason`. For each `requires` entry, set the named input to one of its labels.
   Omitted inputs keep the active preset. The preset label keeps preset parameters unless you specify new values.
   Other labels start with the listed parameter defaults.
5. Keep `graph_ids`, `job_ids`, and `apply_job_ids`. Relay the reason for each `skipped_prims` entry.
   `job_ids` contains every job in graph execution order, with ComfyUI generation first.
   `apply_job_ids` contains only jobs with an apply binding.
   Submission does not wait or apply output itself. Never run the workflow again just to follow it.
6. Call `remix_get_job` directly for each `job_ids` entry. Read first without a wait. Follow [Job queue](../SKILL.md#job-queue).
   Use the generation job ID with `remix_stop_job` to stop generation. Retry with `remix_retry_job`, not submission.
7. Check the Apply state of each `apply_job_ids` entry. If the user approves a pending result that needs manual
   Apply, call `remix_apply_job` with its job ID and `apply=true`. Use `apply=false` to decline or revert job output.
8. If a stage edit needs a manual save, use `remix_save_layer` with the `layer_id` from submission.
   Verify the result with the output checks below.

### Output checks

Use each output's type and `apply_behavior` to plan approval and verification. Apply can start automatically.

- **`texture_file_path` with `replace`:** Use `remix_get_prim_materials` to identify the affected materials.
  A material with `source: game` is shared by every object that the game drew with that texture.
  Tell the user this scope. Ask before submission only if the user ruled out other objects. After Apply, use
  `remix_get_material_inputs` to verify the affected texture bindings against the validated publications. If mesh
  Replace removed a source material, verify the material on the generated mesh instead.
- **`mesh_file_path` with `append` or `replace`:** Identify the affected models and references before submission.
  Use `remix_get_prim_xform` for the model path and `remix_get_model_instances` to find all affected instances.
  Read the relevant references with `remix_get_prim_reference_file_paths`. Explain which references Apply can add
  or replace. Ask for approval if the scope includes other instances. After Apply, verify the new or updated
  reference to the published mesh. Use `remix_get_prim_paths` with `prim_types=["models"]` and `prim_hashes`
  set to the affected model hashes. This finds meshes under each model.
  Read the references on those paths. Resolve each relative reference against the layer that defines it.
  For `append`, also verify that the original reference is still present.
- **`none`:** This output publishes files but does not edit the stage. Check Apply and report the validated paths
  from `remix_get_job`. If every output uses `none`, do not report a stage change or save a layer.

