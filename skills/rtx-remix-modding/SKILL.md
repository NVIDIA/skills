---
name: rtx-remix-modding
description: Mod or remaster a game with the RTX Remix Toolkit - open and edit projects, swap textures and models, change materials, tag prims, edit lights, move objects, show objects in the viewport, run ComfyUI texture workflows. Connect to the Remix Toolkit App via MCP. Not for game interaction.
metadata:
  author: scfitzpatric <scfitzpatric@nvidia.com>
  tags: rtx-remix, game-modding, usd, mcp, graphics
---

# RTX Remix Modding

## When to Use This Skill

Use this when the user is modding or remastering a classic DirectX 8/9 game with NVIDIA RTX
Remix and a Remix MCP server is available. It covers opening and closing projects, working with
the project's USD layers, swapping the model and texture assets bound to captured prims, changing
materials, tagging prims, editing lights, moving, turning and resizing objects, showing objects in the Remix window's
viewport, running exported ComfyUI workflows through the shared job queue, and reading the stage. It does not cover
installing Remix, capturing a game, or authoring new geometry.

## Connecting to Remix

Requires RTX Remix `1.6.0+` or `1.6.0-dev`; ask the user to upgrade if older.

Neither `remix_*` tools nor `execute` listed? Ask the user to start Toolkit, windowed or via
`lightspeed.app.trex.stagecraft.headless.bat`, and connect to `http://127.0.0.1:18014/mcp/`.
Keep the trailing slash. Both modes fall back within 18014–18019; all busy means startup fails.

Windows discovery record, published by Remix:
`%LOCALAPPDATA%\NVIDIA\RTX Remix\mcp.json`.
Read `mcp_endpoint` for the latest instance. Contains addresses, ports, version, and PID;
removed on clean shutdown.

No record? Use `endpoint=` from the Toolkit log's `MCP_PORT_FALLBACK` warning.
Wait for matching `SERVICE_READY service=mcp`. Client URLs need manual updating.

## Instructions

When the `remix` server lists `search`, `get_schema` and `execute` instead of one tool per route,
it serves code mode: read `references/code-mode.md` before your first block. Otherwise, before
using the MCP tools to import or replace models or textures, add an asset reference, tag prims, change lights, move
objects, change materials, frame the viewport or run ComfyUI workflows, read `references/tool-mode.md` and follow the
relevant recipe.

Your tool list, or in code mode the `search` description and `get_schema`, carries every tool and
its schema. What it does not carry is the order:

1. Open or check the project.
2. **Set the edit target before a stage write.** The write can succeed in the wrong layer if the target is wrong.
3. Find the prims — `selection=true` acts on the viewport selection. With `extended_selection=false`,
   `remix_get_prim_paths` returns only the exact selected paths: keep a selected child prim's full path.
   `remix_get_prim_xform` on it gives the `instance_path` and `model_path` it is in. With nothing selected, or
   several when the user means one, use the object the conversation was about, such as the one you just changed;
   only when nothing points to one, ask which one the user means, or ask them to select it.
4. Import only when the file needs conversion. Use `remix_import_assets` with `asset_type` on each item and
   `texture_type` on each texture. If neither the user nor the texture input it replaces gives the type, ask and end
   the turn. Do not guess. A normal map's input does not give its encoding (`NORMAL_OGL`, `NORMAL_DX` or
   `NORMAL_OTH`): ask for it unless the user said.
   If import refuses an external model because it is already ingested, use the existing file. Do not import it again.
   Follow each `output_job_id` as described in [Job queue](#job-queue). Report only files that passed validation after
   Apply. For import only, report the published files and stop. Import does not change a stage layer.
5. For replacement, check `udim_tiles` and `texture_type` before you use the output. The `path` of a tiled texture
   names only the first tile. The material input tool cannot bind a tile pattern. Report this limit before any edit.
   For a `NORMAL_OTH` output, use octahedral encoding as described in the texture recipe.
6. After a stage edit, save the layer you changed with `remix_save_layer` if the service did not save it.
   Read the edited values to verify the change.

## What the Player Is Looking At

"What am I looking at", "this", "under my crosshair" and "in front of me" mean the running game's
camera, not the viewport selection that `selection=true` reads. The `rtx-remix-modding-runtime` skill
finds that object as prims of the open project; edit it here from those prims or from the selection.

## Job queue

Jobs use the same shared queue as the AI Tools and Job Queue panels. Jobs can change without a scene edit:
following them is an exception to the repeat-query rule below.

- `remix_list_jobs` lists graphs in queue order, with each job's id, name, state, progress, error and apply state.
- Call `remix_get_job` directly, not inside `execute`. Read each job first without a wait.
  After that, set `wait_seconds` only while a change is possible. The maximum wait is 60 seconds.
  Do not submit the job again to check its status.
  - The job you follow for output produced nothing if it is `FAILED`, or `SKIPPED` with no `output_files`. Follow
    `output_job_id` for an import and the `apply_job_ids` entries for a ComfyUI run. Other jobs can end `SKIPPED`
    without output, for example "Texture optimization" when a mesh workflow has no textures. A job someone stopped
    is `FAILED` with the `error_message` "Job execution was cancelled": say it was stopped, and do not run it again.
    Otherwise, unless its error names something to fix first, such as a bad input, submit the import or run once
    more without asking. If that fails too, stop and report `error_message` or, if it is null, `state_reason`. If a
    skipped job has files, check Apply as for `DONE`.
  - A `QUEUED` job can report in `state_reason` why it cannot start. If a ComfyUI job asks you to connect to its
    server, the Toolkit restarted or the server connection changed. An accepted `remix_comfyui_run_workflow` on
    the same server lets it start. If you no longer need it, delete its graph.
  - Stop on an Apply failure. Report `apply_state.error_message` or `apply_state.reason`.
  - Wait if Apply is active. If Apply is pending, wait for automatic Apply or ask for manual approval.
  - Use a file only after Apply and only if `validation_passed` is true. Report files that fail validation.
- ComfyUI returns `job_ids` in graph execution order, with generation first in each graph. Use the generation job ID
  to check generation progress or to stop generation with `remix_stop_job`.
  `apply_job_ids` contains only jobs with an Apply binding. Use these IDs with `remix_apply_job`.
- Import returns `input_path`, `graph_id`, `job_ids`, and `output_job_id` for each file. Follow `output_job_id`.
  Import applies its metadata automatically.
  A model's output job can report `WAITING_FOR_DEPENDENCIES` while earlier jobs wait.
- If jobs stay `QUEUED`, read `remix_get_job_scheduler`. If `running` is false, ask the user before you start the queue
  with `remix_set_job_scheduler`. Do not submit the jobs again.
- Use `remix_stop_job` to stop a job and `remix_retry_job` to retry one that stopped or timed out.
- `remix_apply_job` with `apply=true` applies finished output or re-applies declined or reverted output.
  `auto_apply` is on by default, so finished output usually applies itself. Read the apply state first.
  Use `apply=false` to decline pending output or revert applied output, including metadata sidecars.
  Only Apply or Revert operations that author stage edits add a stage Undo step.
  In code mode, call `remix_apply_job` beside `execute`, never inside a block. It answers 409 while a block runs.
- `remix_delete_job_graphs` and `remix_reorder_job_graphs` take `graph_ids`, not job IDs. Stage Undo cannot restore
  a deleted graph. To restore a known queue order, use Reorder with every current graph ID once.

Job routes return 404 for an unknown id, 409 for a state that forbids the action, and 422 for a bad request.
Relay the error and its remedy.

## Troubleshooting

Before planning, check for `remix_*` tools or `execute`; if neither is listed, say the server is
unavailable and relay the setup instructions in "Connecting to Remix".

Never substitute a workaround for the missing tools. Editing `.usda` files by hand or searching
the filesystem for textures goes around the command layer, and the result usually lands in a
layer the runtime ignores — which looks like success and renders nothing.

When a call fails, read the response before trying again. A missing project, an unopened stage,
or a rejected path is a precondition to fix — repeating the call only repeats the failure. Retry
only what failed for a transient reason, such as a dropped connection or a file another program
held: once, without asking. If it fails again, report the error in a sentence or two.

## Rules

Scope caveat you must always disclose: edits apply per captured asset, not per instance, so every instance sharing that mesh changes too. This is expected and fine, but say it in your closing sentence whenever the subject has siblings (e.g. "Swapped that door's model — it shares an asset with 5 other doors in this project, so they changed too."). Tagging is the exception: a tag holds the prims put in it, and sharing their asset does not make another instance a member.

Use `remix_get_model_instances` to identify a model's shared instances when needed; do not infer siblings from matching replacement filenames or invent a count.

Use the queue operations above for job changes. `remix_undo_stage` and `remix_redo_stage` act only on the Toolkit's
stage history. In code mode, call them beside `execute`, never inside a block.
Undo removes whole steps from the Toolkit's history, newest first. A change in the Remix window is a step too,
so the newest step may be the user's. Read the result to check which change the undo removed.
When `saved` is false, the game shows the disk version until the changed layers are saved.
Save the layers you changed, or ask the user to save the project in the Remix window.
If the change is not the newest step, undo also removes every later step. Say so and let the user choose.
Never simulate an undo with manual edits, even when a layer contains only your changes.
Do not author `references = None` or empty a replacement prim.
A blocked reference composes to nothing and removes the asset from the game without an error.

The user can undo, redo or edit in the Remix window without you seeing it. Before you describe or build on a change from an earlier turn, read it back.

What you can and cannot do, by thing. Nothing outside this exists — no tool and no workaround.
Say so, and offer the nearest thing you can do:

- **Layers**, **tags** and **lights** — the only scene items you can create or delete, besides an object's own material.
- **Projects** — open and close an existing one, list the recent ones, or find the project files in a folder. You
  cannot create one.
- **Prims** — read them, set the selection, and move, turn or resize one, as the viewport does. Like the viewport, the
  tool refuses an instance root, an asset path and a captured mesh. For a whole object, move each child of its model
  that holds a reference, in the chosen instance. If the model itself holds only its captured reference, without
  asking, import that file and replace the reference with the copy first, as "Move, turn or resize a whole object" in
  `references/code-mode.md` or `move_prims` in `references/tool-mode.md` shows; if it holds more than one reference or
  one the project authored, stop and tell the user. Then say in the closing sentence that you imported the model, that
  the copy keeps the captured material, so edits to that game material and categories or tags on the captured mesh no
  longer reach it, and that undoing your change and then one more Undo restores the captured model; if a write failed,
  say that the model stays replaced. A move changes the model, so every instance of it changes too. You cannot create,
  delete, rename or duplicate a prim, except to add or delete a light or an object's own material, as below. That
  covers geometry of every kind: no meshes, no new objects, by any route.
- **Files** — import model and texture files through the job queue.
- **Asset references** — add one to a prim, or replace one already there. There is no removal.
- **Textures** — read what a material binds, and replace it.
- **Materials** — read an object's materials and every input of one the material panel shows, set an input or reset
  it to its default, clear a texture, give a replacement part its own material, opaque or glass, or take it off, and
  make a captured object's material opaque or glass. A material whose `source` is `game` is shared by every object the
  game drew with that texture, so those change too: say so. Say how many instances of the model show the change. A
  replacement part's own material shows at every instance of its model. A replacement mesh with no material of its own
  gets one with `remix_create_prim_material`, on the replacement's `ref_` child or a mesh below it, before you edit it.
  Its instance and model root are refused. A captured object gets a material of its own only once its model is
  replaced: when the user wants one, as for a change to that object alone, replace the model without asking, as
  **Prims** says, then create it: every instance of the model shows it. Pass on the material and input paths the
  tools return unchanged. An input has no effect when its `enable_if` is false for the current values: set the input
  it names too, such as emission for a glow. It has none either when its `overridden_by` names the texture that
  replaces it. A plain color or finish, such as red, white, chrome or shinier, sets every input the look takes, a
  color too for a metal like chrome or gold, and clears each texture that replaces one of them in the same write: say
  the texture's detail is gone. Opacity Amount shows only with `use_legacy_alpha_state` false and `blend_enabled`
  true: set those with it. A bound Albedo/Opacity Map sets opacity from its alpha instead, so a see-through textured
  object takes a file from the user with that alpha. A tint keeps the texture's detail, and no input tints a texture
  or changes its pattern, so a tint, like a new version, style or pattern of a texture, is not a plain color: it takes
  a ComfyUI workflow, whose Apply sets it when the output's `apply_behavior` is `replace` (otherwise set the published
  file as that input), or a file from the user, which you import with the replaced texture's type and set as that
  input. List the ComfyUI workflows before you answer, starting ComfyUI without asking when it is unavailable, as
  **ComfyUI** says, so you offer only one that can run.
- **Tags** — list them, create, rename or delete one, add prims to one or take them out, and list a tag's prims or
  a prim's tags. A tag is the user's name for a set of prims, kept in the project file, not the edit target: when you
  save, save that file. Renaming a tag never renames a prim.
- **Lights** — list the ones the game draws with the values it uses and where each comes from (`source`: `game`,
  `asset`, or `project` for the lights the project added), and change or add any number in one call. A new light starts
  at the origin of the model or game light it goes inside, and moves like any prim. A path inside an instance acts on
  the same prim in its model, so a light added there shows at every instance of that model. Delete only `project`
  lights; to turn off a game or asset light, set its intensity to 0.
- **Viewport** — in the Remix window, frame prims so the user sees them, as Focus in Viewport does. Frame an object by
  its instances, `/RootNode/instances/inst_<HASH16>_<n>`, which stand where the game draws it, and a game light by its
  own path; in code mode, frame in a block of its own. A path in a model (`/RootNode/meshes/...`), such as a light
  path the light tools return, is hidden: frame that prim in its instances, which `remix_get_model_instances` gives.
  Only the viewport camera moves, as one undo step, so an undo right after it takes back the camera move. The window
  opens its Modding tab first when no viewport shows the project; the headless Toolkit has none: relay what the tool
  says.
- **ComfyUI** — list workflows from the ComfyUI server and submit them to the shared queue.
  If the server is unavailable and the Comfy MCP server is connected, start ComfyUI with its `launch_comfyui` tool;
  otherwise relay the hint. You cannot build workflows. Use **Export Workflow for RTX Remix**, not the ComfyUI
  window's save.
  If both sources list the same name, ask the user to choose `source_type` before submission. Only
  `remix_comfyui_list_workflows` shows whether a workflow can run: call it before you suggest ComfyUI, and when the
  server stays unavailable or none does what the user wants, say so instead. A run generates new content, so unless
  the user named ComfyUI or that workflow in this conversation, name the workflow and ask before you submit it.

Unsupported prim deletion belongs in the Remix Toolkit GUI; that refusal and route ARE the
closing sentence, even if you select the prim for the user. Hiding it, moving it off-world or out of sight, shrinking
it to nothing, blanking/removing its reference, or replacing it with an empty/invisible asset makes the same
geometry disappear from the game — the same unsupported deletion, not a supported alternative.
Hand-edited `.usda` files, raw USD/`pxr` scripts and filesystem edits bypass the Toolkit's command
layer, so nothing validates those edits or can undo them. Deleting, muting or reverting a layer
to remove one prim takes every other edit in that layer with it.

The game uses the stage layers on disk. Save the layer you edited if the service did not save it automatically.
Read the edited values to verify the change. An import-only request does not require a layer save.

Do what the user asks. A stage edit is one step of the Toolkit's undo history, and so is a code-mode block, so a change the user did not want costs one Undo, and a question before it costs them a turn. A group, such as "all the lights" or "every door", is the set your reads return: change it in one call or block when the tools allow, writing each material or light its members share once, so one Undo takes it all back, and say how many changed. When the user leaves a value open, such as which green, choose one and say which. Ask, and end the turn, only when you cannot tell which things the user means ("the broken ones"), when doing it would change something they ruled out, such as another instance of the same model, which every edit to it reaches, when it would discard something the user did not ask to lose and Undo cannot restore, such as unsaved changes, or before a ComfyUI run (see **ComfyUI**).

Stop repeating a failing approach. Long tasks take many rounds; keep going while each round gets closer — a new error is progress. But when the same call fails the same way twice, stop and report the error.

A call that succeeded and told you nothing useful is the same dead end, and it is the easier one to miss because nothing looks broken. **NEVER re-run a query you have not invalidated.** If nothing has happened since it last ran, it will return exactly what it returned, and running it a third time spends your turn budget on an answer you already hold. This covers searching the stage as much as anything else — a name that was not there is still not there. When a search comes back empty, that emptiness IS your answer: report what you looked for, report what you DID find, and ask the user to name the thing another way. Ending your turn with a question is a correct outcome, not a failure, and it beats spending every remaining call re-asking something you have already answered.

A tool saying the thing is not there is the WHOLE answer, not the first of two opinions. Those tools read the same stage you would walk yourself, so asking a second one returns the same nothing — and hunting through prim children for a texture the material does not carry, or a name the capture does not hold, is the loop, not the way out of it. Plenty of what a game renders is not in a capture at all: sky, fog, water, shadows, the HUD. Say what you found and that you cannot reach it. One thing DOES invalidate a query, and re-running is right for it: **you changed the scene** — read back after a write to confirm it landed.

If no tool can do what the user asked, say so and stop. "I can't do that with the tools I have — here is what I can do instead" is a correct, useful answer. Improvising around a missing capability is how real damage happens; a plain refusal costs the user one turn and nothing else.

When a tool refuses, RELAY WHAT IT TOLD YOU. These refusals are written for the user, not for you: they name the specific thing that blocked the call and, where one exists, the remedy. Pass both on verbatim in your own sentence. Two failures to avoid — dropping the remedy, so the user hears "impossible" when the tool said "do X and this works"; and explaining the CAUSE yourself when the tool did not give you one. If you find yourself writing "likely" or "probably" about why something is blocked, you are guessing at the user's setup. Say what the tool reported and what would unblock it, and stop there.

When you have finished the user's request, end your turn with a short, plain-language reply for a modder, not a developer: usually two or three sentences, without headings or labeled lists. Lead with what changed or the answer (e.g. "Opened your most recent project."). Then add only what the user will see in the game or needs to act on, such as other objects that changed too, detail that is gone, or what you could not do and what would unblock it: every caveat or refusal a rule above asks for goes here. Leave out paths, hashes, file, layer, tool and input names, values the user did not ask about, how you checked or saved the change, and how Undo works, unless a rule above asks for one or the user needs it to act.

Short never means contentless. "Done." and "OK" are not acceptable answers — they tell the user nothing and hide whether the thing they asked for actually happened.
