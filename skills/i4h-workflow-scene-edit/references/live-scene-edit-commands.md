# Live Scene Edit Commands

Command forms of `scripts/live_scene_edit.py`, which applies one operation to the live stage per call. Run each from the repository root.

```bash
arena/.venv/bin/python scripts/live_scene_edit.py add-known-asset \
  --asset surgical_table \
  --prim-path /World/envs/env_0/Table \
  --position 0,0,0

arena/.venv/bin/python scripts/live_scene_edit.py add-cube \
  --prim-path /World/envs/env_0/RedCube \
  --position 0,0,0.3 \
  --size 0.1 \
  --color 1,0,0

arena/.venv/bin/python scripts/live_scene_edit.py scale-by \
  --prim-path /World/envs/env_0/RedCube \
  --factor 2

arena/.venv/bin/python scripts/live_scene_edit.py set-transform \
  --prim-path /World/envs/env_0/Robot \
  --position=-4.64,0,0.8 \
  --rotation 0,0,0

arena/.venv/bin/python scripts/live_scene_edit.py set-view \
  --eye 2.6,-7,3.4 \
  --target=-1.8,0,0.75

arena/.venv/bin/python scripts/live_scene_edit.py camera-from-view \
  --prim-path /World/envs/env_0/RoomCamera

arena/.venv/bin/python scripts/live_scene_edit.py capture-camera \
  --prim-path /World/envs/env_0/RoomCamera \
  --output-path "$I4H_RUN_DIR/room-camera.png" \
  --check "Is the table fully visible, with the tray resting on its top?"

arena/.venv/bin/python scripts/live_scene_edit.py verify-bake \
  --workflow <scene> \
  --snapshot "$BAKE_RUN_DIR/live_scene.json" \
  --check "Is the table fully visible, with the tray resting on its top?"
```

`--check` runs `local-agent/vlcheck.py` on the new capture and writes its verdict, or that visual validation is deferred, to `<capture>.vlcheck.json`; under the Local Agent, `export-scene` refuses unless the bridge session's run directory (or one of its direct subdirectories) holds such a record made after the last helper edit, so recapture with `--check` after the final edit.

`verify-bake` runs on the scene reopened after a bake: it exports the reopened stage with the bake's snapshot as its baseline, compares every prim's transform and scale and every camera's optics, writes `reopened_scene.json` and `verify_bake.json` beside the snapshot, and exits 1 on any mismatch. It matches prims by their path under the environment root, so bake each prim at the path it had live (`BlueCube` stays `BlueCube`, with no new parent Xform); a renamed or re-parented prim is reported missing.

`export-scene` also records the cameras a known asset's preset attaches, such as the G1's `head` camera at `Robot/Asset/head_link/RobotHeadCam`, with their optics, and refuses to write a snapshot when one is missing; under the Local Agent it also refuses until each one has a `capture-camera --prim-path <camera> --check` record made after the last helper edit. In the reopened scene `verify-bake` looks for each one only under the registered embodiment (`Robot/head_link/RobotHeadCam`), which exists only when the scene bakes that embodiment and its manifest declares the camera, and reports a missing or changed one as a mismatch; a G1 baked as a plain USD, whose camera stays at the live path, counts as missing.

With `--check "<rubric>"`, `verify-bake` also captures each camera the snapshot declares in the reopened scene into `verify_bake/` beside the snapshot, one Kit call per camera, and runs `vlcheck.py` on each capture together with the newest live capture of the same camera that `capture-camera --check` recorded in the bake's run directory, preferring one made after the last helper edit.

`verify_bake.json` is written before the captures, with `visual_checks` still `pending`, and again after them. It lists each pair's verdict, `deferred` when the vision model is unavailable, `no live capture` when that camera was never checked live, or `capture failed`; report the last three as unverified, and a verdict marked `live_capture_stale` (the only live capture predates the last edit) as weaker evidence. The verdicts are evidence for the report and do not change the exit status.

When a comma-separated vector begins with a negative number, bind it with `=` (for example, `--position=-0.5,0.5,0.1`) so the argument parser does not treat the value as another option.
