# Driving Remix through code mode

## The tools you see

| Tool | Use it for |
|---|---|
| `execute` | Run one Python block. The block calls Remix tools and returns its answer. |
| `get_schema` | Read a tool's parameters before its first call. |
| `search` | Find `remix_*` tools by what they do. Returns names and descriptions. Its own description names every tool a block can call. |
| `remix_undo_stage`, `remix_redo_stage` | Take back or put back the newest steps of the Toolkit's undo history. Call them on their own, never from a block. |
| `remix_get_job` | Read a job and its Apply state. Call it directly, never from a block. |
| `remix_apply_job` | Apply, decline or revert job output. Call it on its own, never from a block. |

Call every other `remix_*` tool from inside a block. Before saying a capability does not exist, check the tool names in
the `search` description. Read a tool's schema before you call it: a parameter the tool does not define is dropped
without an error or refused, so a misspelled optional argument can do nothing.

## Writing a block

```python
models = (await call_tool("remix_get_prim_paths", {"selection": True, "prim_types": ["models"]}))["prim_paths"]
found = {}
for prim in models:
    references = (await call_tool("remix_get_prim_reference_file_paths", {"prim_path": prim}))["reference_paths"]
    found[prim] = [entry[1][0] for entry in references]
return found
```

- `await call_tool("remix_<name>", {...})` is the only way to reach Remix. Parameters go in one dict, by name.
  It returns the tool's result as a dict; a tool that answers with plain text or a list gives it under `result`,
  such as a save's `{"result": "OK"}`.
- `return` what the answer needs: a count, a few paths, a short summary. Whatever you return comes back to you,
  so returning a 700-item list costs as much as reading it. `print` also works; its text comes back under
  `printed`. A result or printed text over 20,000 characters is cut, with a note saying how much was dropped.
- Put discovery and related edits in one block when possible. Each block is a round trip.
  Nothing you computed survives into the next one except what you returned.
  For a group, find its members in one block and show the user what would change.
  Write in a later block after the user confirms. Submit workflows and follow jobs in separate blocks, as below.

## What the sandbox runs

The sandbox is a subset of Python with no file, network or process access. There is no `pxr`, no `omni` and
no Remix Python API: `call_tool` is the whole interface, so a block can do nothing the tools cannot.

| Works | Does not work |
|---|---|
| f-strings, `str.format`, comprehensions, functions, classes, `try/except` | `open()` and `os` file calls, which raise `PermissionError` |
| `import json`, `re`, `math`, `collections`, `itertools`, `dataclasses`, `datetime`, `asyncio` | `import socket` or `subprocess` |
| `asyncio` imports, but Remix answers one call at a time, so `asyncio.gather` is no faster than a loop | `__import__` and dunder attributes such as `__class__` |

Each block gets 30 seconds of its own run time (time spent waiting on a tool does not count), 10 seconds of sleep
in all, 100 MB of memory and a limited number of `call_tool` calls, which the `execute` description states. A
block that calls a tool once per prim over hundreds of prims hits that limit: narrow the set first, with the
selection or the filters `remix_get_prim_paths` takes.

## When a block fails

A failed call raises an exception. Catch it with `try/except Exception` when you can carry on without that
item; let it propagate when you cannot. A block that raises is taken back as a whole: everything it changed in
the project is undone, and the error tells you which line failed. The layer files the block created are removed with
it, but other files a tool wrote stay on disk, even from the call that failed: after a failed ingest, list the
ingested assets with `remix_get_available_ingested_assets` before concluding nothing was ingested. Fix the cause and
run the whole block again, not the remainder. Edits made elsewhere while the block ran, such as in the Remix window,
are undone with it, and the error says so: tell the user. One case undoes nothing,
and the error says so: the block opened or closed a project, which clears the undo history. Then check what the block
changed before running it again.

A tool's refusal message is written for the user. When a refusal is the answer, relay what it says,
including any remedy it names.

## Undo and saving

A block groups its stage edits into one Undo step. `remix_undo_stage` takes back the newest step and
`remix_redo_stage` restores it. Call both beside `execute`, not inside the block. Any block clears the redo history.
To restore an edit after a block clears that history, run the block that made the edit again.
The newest step can be an edit that the user made in the Remix window. Read the result to verify what Undo changed.
Both tools return `saved`. When it is false, the game still shows the version on disk until the layers
the step changed are saved. Save the layers you changed in that step, as below; when the step was the user's, or you
cannot tell which layers it changed, ask the user to save the project in the Remix window.

The game shows only saved edits. The `execute` description says if the service saves stage edits automatically.
If it does not, keep the `layer_id` from `remix_get_edit_target_layer` before the write. Save that layer in a separate
block after the edit succeeds. Undo of a failed block cannot undo a save.

```python
await call_tool("remix_save_layer", {"layer_id": "<layer_id of the edited layer>"})
```

`remix_apply_job` also runs beside `execute`, never inside a block. Use `apply=false` to decline pending output or
revert applied output. Stage Undo affects only stage edits, not queue changes or file metadata.

## Remix facts that change the answer

- **Where the game looks.** The game reads only `/RootNode/Looks`, `/RootNode/meshes` and `/RootNode/lights`.
  `/RootNode/instances/inst_<HASH16>_<n>` prims are the captured instances of a model: their transforms say
  where each copy stands. A light reaches the game only inside a model or inside one of the game's lights,
  `/RootNode/lights/light_<HASH16>`. The light tools take a path inside an instance and act on the same prim in its
  model.
- **Models are shared.** An edit to `/RootNode/meshes/mesh_<HASH16>`, or to anything under it, changes every
  instance of that model. Tell the user when a model has more than one instance.
- **Units and axes.** World positions and bounds are in stage units along the world's axes: one meter is
  `1 / meters_per_unit` units, a length in units times `meters_per_unit` is in meters, and `up_axis` is up
  (`remix_get_stage_units`). Games differ a hundredfold, so read them rather than assume a unit.
- **The edit target decides where a write lands.** Set it before the first write, as SKILL.md says.

## Recipes

Set the edit target first, as SKILL.md says: each recipe that changes the project saves whichever layer is the edit
target, except "Tag prims", whose changes live in the project file.

### Open a project

```python
return (await call_tool("remix_get_recent_projects", {}))["projects"][:10]
```

The list is newest first, with each project's game and capture. When the user's words match more than one, ask which
one. Then open it and confirm where writes will land. Open a project in a block of its own, then change it in the
next: opening a project clears the undo history, so a block that opens one cannot be undone.

```python
await call_tool("remix_open_project", {"layer_id": "<the project's path>"})
return await call_tool("remix_get_edit_target_layer", {})
```

For a project that is not among the recent ones, ask the user for its path.

### Import a file

Open a local project. Use absolute file paths. One request can mix models and textures.
Set `texture_type` on each texture. If neither the user nor the texture input it replaces gives a texture's type, ask
the user and end the turn. Do not guess.

```python
return await call_tool("remix_import_assets", {
    "items": [
        {"asset_type": "model", "path": "<absolute model path>"},
        {"asset_type": "texture", "path": "<absolute texture path>", "texture_type": "DIFFUSE"},
    ],
})
```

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

End the submit block. Call `remix_get_job` directly with each `output_job_id` as `job_id`.
Read first without a wait. Follow the state rules in [Job queue](../SKILL.md#job-queue).
Import Apply writes metadata only. It does not add a stage Undo step.
For import only, report validated publications. Do not save a layer.

### Replace a model

Use a known validated output or an exact path if available. Otherwise, search `remix_get_available_ingested_assets`.
Ask the user to choose if more than one match remains. See the path rules in
[Driving Remix with the direct tools](tool-mode.md#replace_model_asset).
If the replacement tool says the exact file needs import, end the block and use "Import a file" first.

```python
asset = "<resolved asset path>"
models = (await call_tool("remix_get_prim_paths", {"selection": True, "prim_types": ["models"]}))["prim_paths"]
# A mesh and its subsets, like every mesh of one captured asset, share the asset's references: keep one per asset.
assets = {}
for prim in models:
    references = (await call_tool("remix_get_prim_reference_file_paths", {"prim_path": prim}))["reference_paths"]
    assets.setdefault(references[0][0] if references else prim, prim)
if len(assets) != 1:
    # Nothing changed yet: ask the user which model they mean.
    return {"selected_models": list(assets.values())}
prim = list(assets.values())[0]
instances = (await call_tool("remix_get_model_instances", {"prim_path": prim}))["prim_paths"]
replaced = await call_tool("remix_replace_prim_reference_file_path", {"prim_path": prim, "asset_file_path": asset})
# The new reference is on a `ref_` child of the asset, which the result names: read it back there.
holder = replaced["reference_paths"][0][0]
reference = await call_tool("remix_get_prim_reference_file_paths", {"prim_path": holder})
return {"instances": len(instances), "reference": reference}
```

Every instance shows the new model: say how many. When the `execute` description says changes do not save on their
own, save the edit target in a block of its own, as "Undo and saving" shows.

### Add an asset reference to the selected models

```python
asset = "<an ingested asset path from remix_get_available_ingested_assets>"
models = (await call_tool("remix_get_prim_paths", {"selection": True, "prim_types": ["models"]}))["prim_paths"]
# A mesh and its subsets, like every mesh of one captured asset, share the asset's references: append once per asset.
assets = {}
for prim in models:
    references = (await call_tool("remix_get_prim_reference_file_paths", {"prim_path": prim}))["reference_paths"]
    assets.setdefault(references[0][0] if references else prim, prim)
holders = []
for prim in assets.values():
    appended = await call_tool("remix_append_prim_reference_file_path", {"prim_path": prim, "asset_file_path": asset})
    # The new reference goes on a child of the asset, which the append returns: read it back there.
    holders.append(appended["reference_paths"][0][0])
added = []
for holder in holders:
    added.append((await call_tool("remix_get_prim_reference_file_paths", {"prim_path": holder}))["reference_paths"])
return added
```

Read the new references back on the prims the append returns, as above, before reporting the change: the prim you
appended to does not list them. When the `execute` description says changes do not save on their own, save the edit
target in a block of its own, as "Undo and saving" shows.

### Find what a tag holds

A tag is the user's name for a set of prims. When the user's words could name one ("the crates", "everything
tagged props"), list the tags, match a name, then read its prims:

```python
return (await call_tool("remix_list_tags", {}))["tag_names"]
```

```python
return (await call_tool("remix_list_prims_for_tag", {"tag_name": "<the matching tag>"}))["prim_paths"]
```

When no name matches, say which tags exist and ask. The set is the user's, but matching their words to it is yours:
before a block writes to those prims, reply with them (or how many, past ten) and ask, as SKILL.md says for any group.

### Tag prims

```python
tag = "<the tag's name>"
prims = ["<prim path>", "<prim path>"]
if tag not in (await call_tool("remix_list_tags", {}))["tag_names"]:
    tag = (await call_tool("remix_create_tag", {"tag_name": tag}))["tag_name"]
in_tag = (await call_tool("remix_assign_prims_to_tag", {"tag_name": tag, "prim_paths": prims}))["prim_paths"]
in_tag = set(in_tag)
return {"tag": tag, "missing": [prim for prim in prims if prim not in in_tag]}
```

Put every prim in one call: the result lists the tag's prims afterwards. Create and rename return the tag's name,
which can differ from the one asked for when the project still holds traces of an old tag: use the returned one.
Tags are kept in the project file, not the edit target: when the `execute` description says changes do not save on
their own, save it in a block of its own:

```python
project = await call_tool("remix_get_loaded_project", {})
await call_tool("remix_save_layer", {"layer_id": project["layer_id"]})
```

### Move, turn or resize an object

Move the exact selected prim: a selected child keeps its full path, so only that part moves. A path in a model
(`/RootNode/meshes/...`), such as the `ref_` prim a replace names or the `light_path` the light tools return, cannot be
moved. Before you read or write the xform, `remix_get_model_instances` with that path returns the same prim in each
instance. Use the one under the instance the user picked, so keep that `instance_path` from before a replace. If you do
not know it and several are returned, ask which one, because each instance can be turned differently.

```python
units = await call_tool("remix_get_stage_units", {})
selected = (await call_tool("remix_get_prim_paths", {"selection": True, "extended_selection": False}))["prim_paths"]
if len(selected) != 1:
    return {"selected": selected}
xform = await call_tool("remix_get_prim_xform", {"prim_path": selected[0]})
position = list(xform["world_position"])
position[{"X": 0, "Y": 1, "Z": 2}[units["up_axis"]]] += 1 / units["meters_per_unit"]  # 1 m up
change = {"prim_path": selected[0], "translate": position, "world_space": True}
moved = await call_tool("remix_set_prim_xform", change)
if moved["instance_path"] is None:
    return {"moved": moved}
instances = (await call_tool("remix_get_model_instances", {"prim_path": selected[0]}))["prim_paths"]
return {"moved": moved, "instances": len(instances)}
```

With nothing or several objects selected, nothing has changed yet: ask which one the user means, or ask them to select
it. When the user names the object, use the path they named or that you found for it instead of the selection. If you
have no path for the object the user named, use the selection, and say in the reply that you used the selected object.
A world move adds the offset to `world_position` and sends it as `translate` with `world_space` true. To turn or
resize, send `rotate` (degrees) or `scale` (factors) instead, without `world_space`: both are the prim's own values,
and they replace the ones read, so twice as big is `[value * 2 for value in xform["scale"]]`. A turn with no axis
named is about the up axis: add the degrees to `rotate` at the up axis's index.

The tool writes the prim in the model, so every instance of the model changes: say how many. Like the viewport, it
refuses an instance root, an asset path and a captured mesh. Relay the refusal. For a whole object, use
[Move, turn or resize a whole object](#move-turn-or-resize-a-whole-object), which replaces a captured model first. Do
not move another prim to work around it.

When the `execute` description says changes do not save on their own, save the edit target in a block of its own,
as "Undo and saving" shows.

### Move, turn or resize a whole object

Start from a prim in the chosen instance. The block returns the prims to write to, or the import that a captured
model needs first. See the **Prims** rule in [Rules](../SKILL.md#rules).

```python
xform = await call_tool("remix_get_prim_xform", {"prim_path": "<prim in the chosen instance>"})
instance, model = xform["instance_path"], xform["model_path"]
if not instance or not model:
    return {"xform": xform}
up_axis = (await call_tool("remix_get_stage_units", {}))["up_axis"]  # a turn with no axis named is about it
instances = len((await call_tool("remix_get_model_instances", {"prim_path": model}))["prim_paths"])
layers = (await call_tool("remix_get_layers", {"layer_types": ["capture"]}))["layers"]
captures = [layer["layer_id"] for layer in layers]
query = {"prim_path": model, "absolute_paths": True}
held = (await call_tool("remix_get_prim_reference_file_paths", query))["reference_paths"]
own = [reference for holder, reference in held if holder == model]
if len(own) > 1 or (own and own[0][1] not in captures):
    return {"model_references": own}  # a replacement would drop or change these
if not own:
    query = {"prim_path": instance, "include_children": True}
    parts = (await call_tool("remix_get_prim_reference_file_paths", query))["reference_paths"]
    targets = []
    for holder, _ in parts:  # each part of the instance that holds a reference, whatever its name
        if holder != instance and holder not in targets:
            targets.append(holder)
    return {"targets": targets, "instances": instances, "up_axis": up_axis}
project = (await call_tool("remix_get_loaded_project", {}))["layer_id"]
# Still captured: import the capture's file at its own size
item = {"asset_type": "model", "path": own[0][0], "skip_operations": ["scale_normalization"]}
submitted = await call_tool("remix_import_assets", {"items": [item]})
return {
    "project": project, "instance": instance, "model": model, "captured": own[0], "up_axis": up_axis,
    "import": submitted,
}
```

If it returns `model_references`, nothing changed: the model itself holds more than one reference, or one the project
authored, and a replacement would drop or change them. Tell the user and stop.

For an import, end the block and follow its `output_job_id` as in [Import a file](#import-a-file). Then replace the
model's reference, unless the project or the reference changed during the import:

```python
project, model, captured = "<project>", "<model>", ["<captured path>", "<captured layer>"]
if (await call_tool("remix_get_loaded_project", {}))["layer_id"] != project:
    return {"stopped": "another project is open"}
query = {"prim_path": model, "absolute_paths": True}
held = (await call_tool("remix_get_prim_reference_file_paths", query))["reference_paths"]
if held != [[model, captured]]:
    return {"stopped": "the model's reference changed", "held": held}
replaced = await call_tool("remix_replace_prim_reference_file_path", {
    "prim_path": model,
    "asset_file_path": "<output_files[0].path>",
})
return {"replaced": replaced["reference_paths"]}
```

Then run the first block again with the `instance` it returned as the prim, since a selected part of the captured model
is gone after the replacement: it returns the `targets`, the copy included. Read each target's transform, then write
the same change to each in one block, as in [Move, turn or resize an object](#move-turn-or-resize-an-object). A turn
with no axis named is about `up_axis`: add the degrees to each target's `rotate` at that axis's index. If
`targets` is empty, say that you could not find the object's replacement, and stop. If the write fails after the
replacement, say that the model stays replaced and that one Undo restores the captured model.

### Change many lights

`remix_list_lights` returns each light with the values the game uses for it, a captured light's own values included;
its `prim_path` narrows the list to one asset or one of the game's lights. Compute each new value from the one listed
for that light: half as bright is half of its listed intensity. "All the lights", or any set the user did not name one
by one, is a group: find it in one block, reply with each light and its new value if ten or fewer, otherwise how many
lights of each type would change, as SKILL.md says, and write once the user confirms.

```python
lights = (await call_tool("remix_list_lights", {}))["lights"]
if len(lights) <= 10:
    return {light["light_path"]: [light["intensity"], light["intensity"] / 2] for light in lights}
types = {}
for light in lights:
    types[light["light_type"]] = types.get(light["light_type"], 0) + 1
return types
```

Reply with that and end the turn. Once the user confirms, change every light in one call:

```python
lights = (await call_tool("remix_list_lights", {}))["lights"]
changes = [{"light_path": light["light_path"], "intensity": light["intensity"] / 2} for light in lights]
changed = (await call_tool("remix_set_light_properties", {"lights": changes}))["lights"]
return {"changed": len(changed)}
```

Each entry names a light and only what changes: a property left out keeps the value the game uses. The call returns
every light it was sent, as it is afterwards, so return a count rather than the list.

When the `execute` description says changes do not save on their own, save the edit target in a block of its own,
as "Undo and saving" shows.

### Add lights

A light goes inside a model, `/RootNode/meshes/mesh_<HASH16>`, or inside one of the game's lights; a distant light
only inside one of the game's lights. An instance, or a prim in one, is also a valid parent: the light goes into the
same prim of its model, and the reply gives the model light path. It starts at that prim's origin: to put it
somewhere, see "Put a light above an object". A light inside a model shows at every instance of it: say how many.

```python
lights = [
    {"parent_path": "<a model or one of the game's lights>", "light_type": "SphereLight", "color": [1.0, 0.8, 0.6]}
]
return (await call_tool("remix_create_lights", {"lights": lights}))["lights"]
```

Put every requested light in `lights` and create them in one call; one bad entry creates none. Each light starts
with the size and brightness the Remix window gives a light of its type; pass only the properties to set over them.
A warm light is a color such as `[1.0, 0.8, 0.6]`, or `enable_color_temperature` set to `True` with a
`color_temperature` near 2700.

A game light has no instances. For lights added inside models, count each model's instances in a read block of its
own, one call per model; split more models than a block's call limit across blocks:

```python
instances = {}
for model in ["<a model that got a light>"]:
    instances[model] = len((await call_tool("remix_get_model_instances", {"prim_path": model}))["prim_paths"])
return instances
```

When the `execute` description says changes do not save on their own, save the edit target in a block of its own,
as "Undo and saving" shows.

### Put a light above an object

Add the light at the object's instance: it goes into the model and shows at every instance. Then move it at the
`instance_light_path` the tool returns: the spot is the center of `world_bounds`, raised to `world_bounds.maximum` on
the up axis.

```python
units = await call_tool("remix_get_stage_units", {})
axis = {"X": 0, "Y": 1, "Z": 2}[units["up_axis"]]
selected = (await call_tool("remix_get_prim_paths", {"selection": True, "extended_selection": False}))["prim_paths"]
if len(selected) != 1:
    return {"selected": selected}
instance = (await call_tool("remix_get_prim_xform", {"prim_path": selected[0]}))["instance_path"]
if instance is None:
    return {"selected": selected}
xform = await call_tool("remix_get_prim_xform", {"prim_path": instance})
new = [{"parent_path": instance, "light_type": "SphereLight"}]  # the type and properties asked for, if any
(light,) = (await call_tool("remix_create_lights", {"lights": new}))["lights"]
bounds = xform["world_bounds"]
spot = [(low + high) / 2 for low, high in zip(bounds["minimum"], bounds["maximum"])]
spot[axis] = bounds["maximum"][axis] + 2 / units["meters_per_unit"]  # 2 m above its top
await call_tool(
    "remix_set_prim_xform", {"prim_path": light["instance_light_path"], "translate": spot, "world_space": True}
)
count = len((await call_tool("remix_get_model_instances", {"prim_path": instance}))["prim_paths"])
return {"light": light["light_path"], "instances": count}
```

With nothing or several objects selected, nothing has changed yet: ask which one the user means, or ask them to select
it. When the user names the object, use the path they named or that you found for it instead of the selection. If you
have no path for it, use the selection, and say in the reply that you used the selected object. The light shows at
every instance of the model, at the same spot relative to each: say how many.

When the `execute` description says changes do not save on their own, save the edit target in a block of its own,
as "Undo and saving" shows.

### Delete lights

Only lights whose `source` is `"project"` can be deleted. A `"game"` light came from the game; an `"asset"` light
is inside an asset's file. Turn either of those off with intensity 0 using `remix_set_light_properties` instead.
For "the lights I added", find the project lights in a read block:

```python
lights = (await call_tool("remix_list_lights", {}))["lights"]
paths = [light["light_path"] for light in lights if light["source"] == "project"]
return paths if len(paths) <= 10 else {"lights": len(paths)}
```

Reply with those paths (or how many, past ten) and ask, as SKILL.md says for any group. After the user confirms,
delete every confirmed path in one call:

```python
return await call_tool("remix_delete_lights", {"light_paths": ["<confirmed path>", "<confirmed path>"]})
```

The call returns the layers it changed: every layer that defined the lights, not only the edit target. When the
`execute` description says changes do not save on their own, save each of them with `remix_save_layer` in a block of
its own.

### Change a material

With `prim` left `None`, the block uses the exact selection, so a selected part is changed alone. For the whole object
while a part is selected, set `prim` to the `instance_path` that `remix_get_prim_xform` returns for the part; when it
is null, or refused because the part has no transform, ask which object the user means, never change the part instead.
When the user names the object, set `prim` to its path. `prim` is never a material path.

```python
words = "roughness"  # the user's words for the input; each must be in its name, label or texture file name
value = 0.2  # the new value, in the input's type
prim = None  # on the run after the user agreed, the prim the block returned
approved = []  # on that run, the changes the block returned, unchanged
if prim is None:
    query = {"selection": True, "extended_selection": False}
    selected = (await call_tool("remix_get_prim_paths", query))["prim_paths"]
    if len(selected) != 1:
        return {"selected": selected}
    prim = selected[0]
instances = (await call_tool("remix_get_model_instances", {"prim_path": prim}))["prim_paths"]
found = await call_tool("remix_get_prim_materials", {"prim_path": prim})
materials = found["materials"]
if not materials:
    return {"materials": []}
texture = isinstance(value, str)
changes = []
labels = {}
for material in materials:
    query = {"prim_path": material["prim_path"], "search": words, "textures": texture}
    matches = (await call_tool("remix_get_material_inputs", query))["inputs"]
    if len(matches) != 1:
        # Nothing changed yet: choose other words from these labels and descriptions, or ask the user.
        query = {"prim_path": material["prim_path"], "textures": texture}
        inputs = (await call_tool("remix_get_material_inputs", query))["inputs"]
        return {material["prim_path"]: [[entry["label"], entry["description"]] for entry in inputs]}
    if matches[0].get("overridden_by"):
        # Nothing changed yet: a texture replaces this value in the game.
        return {"overridden_by": {matches[0]["label"]: matches[0]["overridden_by"]}}
    changes.append([matches[0]["property_path"], value])
    labels[matches[0]["property_path"]] = matches[0]["label"]
own = materials == [found["own_material"]]
if (approved or not own or value == "") and changes != approved:
    # Nothing changed yet: the user confirms these changes first.
    return {"prim": prim, "changes": changes, "labels": labels, "materials": materials, "instances": len(instances)}
await call_tool("remix_set_material_inputs", {"inputs": changes})
return {"instances": len(instances), "written": changes}
```

The block writes without asking only one input of `prim`'s `own_material`, when the object draws with it alone, to a
value other than `""`. Otherwise it writes nothing and returns `changes`: name each material and input by its label
and ask. Never narrow or widen the list yourself: set `prim` to a part or use other words. Once the user agrees, run
it again with `prim` and `approved` set to the `prim` and `changes` it returned, unchanged; if what it would change
differs, it stops with the new list. Say how many of this model's `instances` show the change; a captured
`mat_<HASH>` material (`source` `game`) is also shared by every object the game drew with that texture, and those
change too. `{"materials": []}`: give the object a material first ("Give an object its own material or make it
glass"). The write returns no data: read it back with `remix_get_material_inputs` in a block of its own.

When the user names a material, skip the block: read and write it with `remix_get_material_inputs` and
`remix_set_material_inputs`; other objects may draw with it: say so and ask first. A texture property path gives its
material through `remix_get_texture_material`, a hash its textures through `remix_get_textures`.

The block stops before it writes when the input's `overridden_by` names the texture input that replaces it in the
game. An input also has no effect when its `enable_if` is false for the current values. Either way, tell the user, and
change the input it depends on only if they agree.

### Give an object its own material or make it glass

A replacement part's own material, opaque or glass, shows at every instance of its model. Pass its `ref_` child or a
mesh below it: Create refuses the instance and the model root.

```python
translucent = False  # True for glass
prim = None  # on the run after the user agreed, the prim the block returned
approved = None  # on that run, the replaces value the block returned, unchanged
if prim is None:
    query = {"selection": True, "extended_selection": False}
    selected = (await call_tool("remix_get_prim_paths", query))["prim_paths"]
    if len(selected) != 1:
        return {"selected": selected}
    prim = selected[0]
found = await call_tool("remix_get_prim_materials", {"prim_path": prim})
if found["covered_by"]:
    # A parent's own material covers the part: one of the part's own would not show
    return {"prim": prim, "covered_by": found["covered_by"]}
own = found["own_material"]
if own and own["translucent"] == translucent:
    # Its own material already has that type: creating one would replace it and its edits
    return {"unchanged": own}
if own != approved:
    # Nothing changed yet: creating one would replace the part's own material and its edits
    return {"prim": prim, "replaces": own}
await call_tool("remix_create_prim_material", {"prim_path": prim, "translucent": translucent})
return await call_tool("remix_get_prim_materials", {"prim_path": prim})
```

`unchanged`: its own material already has that type, so its edits stay: say so. `replaces`: Create would replace its
own material and lose its edits: tell the user and ask; once they agree, run the block again with `prim` and
`approved` set to the `prim` and `replaces` it returned, unchanged. `covered_by`: a parent's own material covers the
part, so one of its own would not show and the block never creates it: tell the user, and offer to change the
parent's material ("Change a material") or to work on the parent. `remix_remove_prim_material` on the same prim
takes its own material off.

A captured object gets a material of its own only once its model is replaced ("Replace a model"): say so, and offer
that or the shared change. To make it glass, list its materials with `remix_get_prim_materials`. Name those with
`source` `game` and `translucent` false, say each changes every object that shares it, and ask; then call
`remix_set_material_type` with `translucent` true on each. Never call it on a replaced model's instance or model root:
use the block above on the `ref_` child. Relay a refusal with the remedy it names. Read the result back with
`remix_get_prim_materials`.

### Replace a texture

See [Driving Remix with the direct tools](tool-mode.md#replace_texture) for tiled textures and converted normal maps.
For one file that does not need a separate encoding change, use the "Change a material" block. Set `value` to the
validated path and `words` to the map name. For a file and encoding change, send both input values together.

### Clear a texture

Clearing changes every object drawn with the material. Set `prim` to the object or material the user names, or leave
it `None` for the selection; `words` also match the texture's file name. Show the user what the block returns, ask,
and end the turn.

```python
words = "albedo"  # the user's words for the texture, or its file's name
prim = None  # the object or the material the user names, if any
if prim is None:
    query = {"selection": True, "extended_selection": False}
    selected = (await call_tool("remix_get_prim_paths", query))["prim_paths"]
    if len(selected) != 1:
        return {"selected": selected}
    prim = selected[0]
materials = (await call_tool("remix_get_prim_materials", {"prim_path": prim}))["materials"]
textures = {}
for material in materials:
    query = {"prim_path": material["prim_path"], "search": words, "textures": True}
    inputs = (await call_tool("remix_get_material_inputs", query))["inputs"]
    found = [
        {"property_path": entry["property_path"], "label": entry["label"], "value": entry["value"]}
        for entry in inputs
        if entry["value"]
    ]
    if found:
        textures[material["prim_path"]] = found
return textures
```

Once the user agrees, pass that result unchanged as `previewed`. The block clears exactly those textures; when one is
no longer the one the user agreed to clear, it writes nothing and returns `changed`: show the user and ask again. The
write returns no data: read the result back with `remix_get_material_inputs` in a block of its own.

```python
previewed = {"<material>": [{"property_path": "<path>", "value": "<file>"}]}  # the read block's result, unchanged
changed = {}
for material, entries in previewed.items():
    inputs = (await call_tool("remix_get_material_inputs", {"prim_path": material}))["inputs"]
    current = {entry["property_path"]: entry["value"] for entry in inputs}
    for entry in entries:
        if current.get(entry["property_path"]) != entry["value"]:
            changed[entry["property_path"]] = current.get(entry["property_path"])
if changed:
    return {"changed": changed}
clears = [[entry["property_path"], ""] for entries in previewed.values() for entry in entries]
await call_tool("remix_set_material_inputs", {"inputs": clears})
return {"cleared": clears}
```

Save every material write above as "Undo and saving" shows.

### Show prims in the viewport

In the Remix window, frame prims as Focus in Viewport does. Pass an object's instances,
`/RootNode/instances/inst_<HASH16>_<n>`: they stand where the game draws it, while its model under `/RootNode/meshes` is
hidden in the viewport. Pass a game light, `/RootNode/lights/light_<HASH>`, by its own path. A path in a model, such as
the `light_path` the light tools return or a replace's `ref_` prim, is hidden too: pass that prim in each instance,
which `remix_get_model_instances` returns for the path. To show the selection, read it with `selection=true` and
`extended_selection=false`: the extended selection adds models and materials, which are refused. The paths in one call
are framed together:

```python
return await call_tool("remix_focus_in_viewport", {"prim_paths": ["<instance path>", "<instance path>"]})
```

Frame in a block of its own: the headless Toolkit, which has no viewport, refuses the call, and a refusal the block does
not catch takes back its changes. Prims that cannot be drawn, such as materials, are refused too. The window opens its
Modding tab first when no viewport shows the project. When the call says nothing was framed, tell the user what it
says.

### Run a ComfyUI workflow on selected objects

Read each tool's schema before its first call. Filter the catalog by exact name before you return any entries:

```python
catalog = await call_tool("remix_comfyui_list_workflows", {})
if catalog["status"] == "unavailable":
    return {"hint": catalog["hint"]}
return [
    {"name": workflow["name"], "source_type": workflow["source_type"], "usable": workflow["usable"]}
    for workflow in catalog["workflows"] if workflow["name"] == "<requested name>"
]
```

If the server is unavailable and the Comfy MCP server is connected, start ComfyUI with its `launch_comfyui` tool,
outside `execute`, then list again. Otherwise relay the `hint`. You cannot build workflows.
Ask for **Export Workflow for RTX Remix**, not a workflow saved in the ComfyUI window.
If both sources have the requested name, ask the user to choose `source_type` before submission.

In a separate block, select the entry by `name` and `source_type`. Return its `reason` if `usable` is false.
For a usable workflow, return output types and Apply behavior. Return only the input and resolver details you need.
Split large details across blocks so each result fits the 20,000-character limit. Do not use a truncated result.
Each input has a port ID, a name, a type, a preset `default`, and `resolvers`. Inspect each resolver's `parameters`,
`requires`, `stage_wide`, and `unavailable_reason` before use.

Read the exact selection before submission:

```python
return (await call_tool("remix_get_prim_paths", {"selection": True, "extended_selection": False}))["prim_paths"]
```

Keep each full path, including selected child paths. If the path list is truncated, ask the user for a smaller selection.
Use the output checks in [Driving Remix with the direct tools](tool-mode.md#output-checks) before submission and
after Apply. For material outputs, use `remix_get_prim_materials` on the selection paths in separate blocks.
Return only the necessary material records. Split material input and mesh reference reads across blocks.
Use at most 50 calls per block. Use fewer calls if the result exceeds 20,000 characters.
Keep the confirmed paths between blocks. Confirm a group the user did not name one by one, as SKILL.md requires.

A `stage_wide` resolver ignores `prim_paths`. Check the preset defaults too. For selected objects, choose only
options that are not stage-wide. For a whole-stage request, describe the scope and ask the user to confirm first.
For outputs that edit the stage, confirm the edit layer and keep its ID with the returned job IDs. Read the target
in the submit block. If it differs from the confirmed layer, stop before submission:

```python
layer_id = (await call_tool("remix_get_edit_target_layer", {}))["layer_id"]
if layer_id != "<confirmed layer_id>":
    return {"current_layer_id": layer_id}
return {"layer_id": layer_id, "submission": await call_tool("remix_comfyui_run_workflow", {
    "name": "<listed workflow name>",
    "prim_paths": ["<confirmed selected path>"],
    "inputs": {"<port id or unique input name>": {
        "resolver": "<listed label>",
        "parameters": {"<name>": "<value>"},
    }},
})}
```

For outputs that only publish files, omit the layer check and return the submission alone. Add `source_type` when needed.
Use only listed labels and parameter names. Use a listed choice if the parameter has choices.
Do not select an option with `unavailable_reason`. For each `requires` entry, set the named input to one of its labels.
Omitted inputs keep the active preset. The preset label keeps preset parameters unless you specify new values.
Other labels start with the listed parameter defaults.

The response supplies `graph_ids`, `job_ids`, `apply_job_ids`, and `skipped_prims` with exclusion reasons.
`job_ids` contains every job in graph execution order, with ComfyUI generation first.
`apply_job_ids` contains only jobs with an apply binding. Relay the reason for each skipped prim.
Submission adds jobs to the shared queue. It does not wait or apply output itself.

End the submit block. Call `remix_get_job` directly for each `job_ids` entry. Read first without a wait.
Follow the state rules in [Job queue](../SKILL.md#job-queue).
Stop generation with `remix_stop_job` and the generation job ID. Do not submit again to check status or retry.
Do not wait for a job in a block. A block holds the Undo group open and the window refuses Undo.
User edits during the block join its Undo step. If the block fails, it can also undo those edits.

Check the Apply state of each `apply_job_ids` entry. If the user approves a pending result that needs manual Apply,
call **`remix_apply_job` beside `execute`** with `apply=true`. Use `apply=false` to decline or revert job output.

If a stage edit needs a manual save, call `remix_save_layer` with the `layer_id` kept from submission.
Apply writes to that layer, even if the current edit target changed. For file-only output, do not save a layer.
Verify the result with the output checks in the direct-tool recipe. Report only changes that those checks verify.
