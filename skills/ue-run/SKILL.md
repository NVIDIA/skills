---
name: ue-run
description: Launch and drive Unreal Engine sessions on Windows. Use preflight to resolve projects, maps and binaries and check module and plugin manifests before launch. The prepare command previews required project plugin changes and applies approved changes on request. Other commands open the editor or a standalone game, manage Play In Editor, read or move cameras, capture screenshots, record MP4s, and lock input. The compare command measures SSIM between existing PNGs offline on any supported platform. Live operations require a local Unreal installation. Use the project build workflow for compilation and ue-profile-gpu for GPU profiling.
license: CC-BY-4.0 AND Apache-2.0
metadata:
  author: Kevin Myers <kmyers@nvidia.com>
  domain: graphics
  tags:
    - unreal-engine
    - unreal
    - ue5
    - game-engine
    - screenshot
    - video-capture
    - automation
user-invocable: true
allowed-tools: PowerShell, Bash, AskUserQuestion
permissions:
  - file_read
  - file_write
  - env
  - network
---

# Unreal Engine session control

Open, run, and drive Unreal Engine sessions — editor, Play In Editor, or
standalone game — and capture verified evidence from them.

**Use this when** a request names an Unreal project or map, or asks to open the
editor, play a level, inspect or move a camera, take a screenshot, record a clip,
or compare captured images.

**Not this skill:** compiling or building a target; measuring GPU pass cost, which
belongs to `ue-profile-gpu`; capturing the desktop or unrelated applications.

**Requires** native Windows and a local Unreal Engine installation for live
session operations. Comparing existing PNGs is offline and needs neither
Windows, an engine installation, nor a running session.

Use `scripts/ue-run.py`; do not recreate its project search, map matching,
RemoteControl setup, HTTP calls, process selection, capture validation, or
cleanup in shell.

## Route the request

| User intent | Command | Default |
|---|---|---|
| Check project/map/arguments and module binaries | `preflight` | Read-only |
| Open editor | `launch --mode editor` | Visible |
| Play/open/watch game | `launch --mode game --visible` | Windowed and screenshot-ready |
| Autonomous screenshot/test | `capture` | Verified PNG; owned process cleaned up |
| Identify or inspect a running Unreal process | `attach` | Read-only; refuses ambiguity; does not create a session record |
| Stop a managed Unreal session | `stop --session <session-id>` | Verifies process identity before stopping |
| Begin/end Play In Editor | `play`, `end-play` | Requires startup `play` capability |
| Read current camera | `viewpos` | Read-only |
| Autonomous motion proof | `record` | Verified MP4; owned process cleaned up |
| Capture the next N seconds | `record-clip` | Fresh ring; Unreal remains running |
| Save the current recording tail | `record-save` | Recording remains active |
| Manage repeated recording | `record-start`, `record-stop` | 60-second ring |
| Move current camera | `move-camera` | Preserves active sequences |
| Lock/unlock visible-game input | `input-lock` | `--unlock` releases |
| Compare existing PNGs / SSIM | `compare` | Offline; dimensions must match — recapture, never resize |

Pass named project and map hints separately with `--project-query` and
`--map-query`; pass exact paths with `--project` and `--map`.

For existing captures, run the comparison directly without session preflight:

```shell
python <skill-dir>/scripts/ue-run.py compare --baseline <baseline.png> --current <current.png> --json
```

If dimensions differ, report both sizes and recapture at a matching resolution
before comparing. Never resize, crop, or pad either image to force an SSIM score.
If recapture is unavailable, report that blocker and leave the score unavailable.

## Stopping a session and handling blocked operations

Recover the session ID from the launch result or the session records listed under
Follow-on commands and safety. Match the record's project and PID to the requested
target; `stop` verifies the live process identity before acting. On Windows,
`attach --pid <pid> --json` can inspect a candidate without changing it. It does
not create a managed record or make an externally launched process stoppable via
`stop --session`. Never fabricate a record or guess a session ID. If no matching
record exists, report that limitation and give the user the verified target
details to identify and close the intended instance.

When the platform, process inspection, or required session is unavailable,
report the blocked operation, the diagnostic, and any steps already completed.
Do not claim a process stopped, a camera moved, or an artifact was captured
without verification. Preserve the same rules in manual guidance: never suggest
terminating Unreal by process name, and never act on an unrelated session.

For a camera or other capability failure, first use the returned diagnostic to
establish the cause. If it confirms a missing startup capability, explain that
the grant cannot be added to the running process and use the emitted relaunch
arguments for the intended target. Do not replace them with retries, plugin
toggles, or invented flags. If inspection was blocked and no such diagnostic is
available, request it rather than assume that every camera failure needs a relaunch.

## Launch, capabilities, and camera

Prefer `--engine-root`; use `--exe` only for a nonstandard binary. Windows is one
platform for every architecture, so engine-root resolution covers x64 and Arm64
alike: all binaries live in `Engine/Binaries/Win64`, and a non-x64 build appends
its architecture to the base name (`UnrealEditorarm64.exe`).

```shell
python <skill-dir>/scripts/ue-run.py preflight --mode game --engine-root <root> --project-query <name> --map-query <name> --json
python <skill-dir>/scripts/ue-run.py launch --mode editor --engine-root <root> [--project <file>] [--map <content-path>] --json
python <skill-dir>/scripts/ue-run.py launch --mode game --visible --engine-root <root> --project <file> --map <content-path> --json
```

Preflight and launch check the editor's `.modules` manifest, project modules,
and enabled plugins (including transient RemoteControl/HardwareEncoders and
their plugin dependencies). Missing DLLs/manifests and incompatible build IDs
return `needs-build` before a process starts. JSON includes `binary_validation`
with the affected modules, paths, build IDs and dependency chains, plus build
remediation. This is read-only and does not check source freshness or DLL imports.
Custom hosts outside the UnrealEditor family report the check as not applicable.

Resolution accepts `720p`, `1080p`, `1440p`, `4k`, or `WxH`. The `--camera`
option takes six finite values in the order `X Y Z Pitch Yaw Roll`.

For game launch, preflight, or record with `--camera`, choose at most one
policy:

- Default `auto`: preserve sequences first; take control only if verification
  proves placement did not stick.
- `--preserve-sequences`: never take sequence control.
- `--take-camera-control`: explicitly take control.

One-shot `capture` always takes control: stopping sequences is safe for a
still. Recording is the opposite — see MP4 recording.

RemoteControl capabilities are fixed at process startup. Every project-backed editor or game launch
grants loopback-only `inspect` and `capture`, so follow-on camera inspection and
high-resolution screenshots work by default. Request startup-only capabilities
for camera movement, sequence takeover, recording, or input control when needed:

| Operation | Capability |
|---|---|
| Camera and world inspection | `inspect` (baseline) |
| Verified editor, PIE, or game PNG | `capture` (baseline) |
| Camera transform and rotation | `camera` |
| Explicit sequence takeover | `camera`, `sequence` |
| MP4 recording (standalone game only) | `recording` |
| Visible input lock (standalone game only) | `input` |
| Start/end PIE | `play` (editor process only) |

Recording remains opt-in because it loads hardware encoder support and allocates
encoder resources. A capability cannot be added to an existing process; use
emitted relaunch arguments when one is missing.

## Editor and Play In Editor

RemoteControl serves both editor and game processes. Editor operations use the
active level-editor viewport; PIE operations use the selected live play world.
The script discovers subsystem instances, controllers, and sequence players from
returned object paths. Never substitute guessed instance names or PIE prefixes.

```shell
python <skill-dir>/scripts/ue-run.py launch --mode editor --engine-root <root> --project <file> --rc-capability camera --rc-capability sequence --rc-capability play --json
python <skill-dir>/scripts/ue-run.py viewpos --session <session-id> --json
python <skill-dir>/scripts/ue-run.py play --session <session-id> --json
python <skill-dir>/scripts/ue-run.py screenshot --session <session-id> --output <png> --json
python <skill-dir>/scripts/ue-run.py end-play --session <session-id> --json
```

`attach`, `viewpos`, `move-camera`, and `screenshot` accept `--session` or
`--pid`, `--context auto|editor|pie|game`, and `--pie-world <object-path>`.
Default `auto` prefers PIE while a play session is running, then returns to
the editor viewport after it ends. Multiple PIE clients return `needs-choice`;
rerun with an emitted `--pie-world` value. Targets are resolved again on every
command. Stale worlds and target changes fail rather than selecting another view.
An optional `--map` checks the live map; it does not select or load a world.

`play` and `end-play` require a session or exact PID and are idempotent. They
wait for the resulting state. `--context editor` during PIE requires an explicit
`end-play` first; the script never stops PIE implicitly. `attach` and `viewpos`
do not move the camera, pause playback, eject piloting, or change viewport settings.

Editor camera movement preserves piloting and Sequencer control unless takeover
is authorized. `--take-camera-control` pauses the editor timeline, releases its
camera-cut lock, and ejects piloting before moving the viewport; the result reports
these changes. Editor launch `--camera` uses the same auto/preserve/takeover policy
as game launch. Legacy editor `--bugitgo` also uses verified camera placement.
Gameplay takeover restores the selected controller's existing pawn if ending a
camera cut leaves the controller itself as the view target.

Use `capture --mode editor` for an owned, visible editor screenshot session.
The default `capture` mode remains game. Editor screenshots call the automation
screenshot function directly, preserve Game View, and verify the resulting PNG;
do not use the editor's `HighResShot` console UI. Existing-session screenshots
also accept `--output` and return a verified artifact.

Editor-process recording and input locking are unsupported, including during PIE.
Use standalone `--mode game` for those operations. Asset-editor preview viewports
and Simulate In Editor are outside this workflow. Projectless editor launch opens
the project browser and does not promise world-dependent RemoteControl operations.

## Still capture

Use `capture` for a one-shot owned session. It waits for a verified PNG and
cleans up unless `--keep-running` is explicit.
The default PNG is saved under `Saved/ue-run/captures/` in the resolved
project. For an engine-only session, use the checkout's `Engine/Saved/ue-run/captures/`.
`--output` copies the verified PNG to the requested file or directory.

```shell
python <skill-dir>/scripts/ue-run.py capture --engine-root <root> --project <file> --map <content-path> --resolution 1920x1080 [--camera X Y Z P Y R] [--output <png-or-dir>] [--compare-to <png>] --json
```

Use `--visible --lock-input` only when an external graphics tool needs a real
swapchain.

## MP4 recording

Recording requires a visible, presenting window. Do not minimize it, and do not
use offscreen rendering. Defaults are 10 seconds, `1080p`, 30 FPS, and 20 Mbps.
If the user asks to record a clip without a duration, use 10 seconds.

A record `--camera` preserves active level sequences by default (`auto`
policy) so the scene keeps its motion — stopping sequences freezes exactly
what a recording exists to show. Placement escalates to stopping sequences
only if verification proves the camera did not stick; the emitted camera
action reports `sequence_policy` and `fallback_attempted`. Use
`--preserve-sequences` to fail instead of escalating (motion evidence), or
`--take-camera-control` to record a deliberately static scene.

The requested duration is a strict minimum. Normal periodic IDRs preserve
inter-frame compression quality, so the finalized clip may extend by up to one
GOP plus mux slack. At the default 30 FPS, a 10-second request is accepted from
10.000 through 20.777 seconds. The script owns ring sizing, retries, keyframe and
presentation checks, container validation, and cleanup; use its result rather
than reproducing those rules.

Recording logs and MP4s are written to the project's `Saved/ue-run/logs/` and
`Saved/ue-run/recordings/`. With `--output`, the CLI copies the verified clip to
the requested file or directory.

Use `record` for a one-shot owned session:

```shell
python <skill-dir>/scripts/ue-run.py record --engine-root <root> --project <file> --map <content-path> --visible --duration 10 --output <mp4-or-dir> --json
```

For reusable recording, grant `recording` at launch:

```shell
python <skill-dir>/scripts/ue-run.py launch --mode game --visible --engine-root <root> --project <file> --map <content-path> --rc-capability recording --recording-resolution 1080p --recording-fps 30 --json
python <skill-dir>/scripts/ue-run.py record-clip --session <session-id> --duration 10 --output <mp4-or-dir> --json
python <skill-dir>/scripts/ue-run.py record-start --session <session-id> --buffer-seconds 60 --json
python <skill-dir>/scripts/ue-run.py record-save --session <session-id> --duration 10 --output <mp4-or-dir> --json
python <skill-dir>/scripts/ue-run.py record-stop --session <session-id> --json
```

Use `record-clip` when the request is to capture the next N seconds, and
`record-save` for the current tail. On failure, use only emitted recovery
arguments. Relaunch sessions that predate the managed timing policy.

## Structured results and setup

Use `--json` for agent workflows. Read the exit code, `ok`, and `status`
together. Handle these common statuses as follows:

- `ok` / exit `0`: report the resolved session and verified artifacts.
- `needs-choice` / exit `3`: ask once using only emitted `candidates`, then rerun
  with the selected exact value.
- `needs-setup` / exit `4`: explain the proposed persistent change and obtain
  approval if it is not already authorized. Use the `prepare --apply` workflow
  below to make the approved change; do not edit the `.uproject` file directly.
- `needs-build` / exit `5`: use `binary_validation` and `remediation` to identify
  missing or incompatible dependencies. Restore missing plugins and build the
  project editor target (or UnrealEditor) with the listed enabled plugins and
  ShaderCompileWorker, then rerun the same authorized command. Do not rewrite
  manifest build IDs or disable rendering features to bypass this check.
- `invalid` / exit `2`: report the invalid or missing input.
- `unsupported-platform` / exit `2`: live session commands require native
  Windows. Follow the blocked-operation guidance above; offline `compare`
  remains available on other platforms.
- `process-list` / exit `1`: report the process-inspection error and any
  `unreadable_processes` returned. Unreadable processes are not evidence that
  Unreal has exited. Resume target operations only when identity can be verified.
- `failed` / exit `1`: report `error` and `step`. Use only emitted recovery or
  relaunch arguments; do not invent a retry. `process_retained: true` means a
  failed launch left Unreal running: run the emitted `stop_args` before any
  retry, or ask the user to close the reported PID when none are emitted.
  `holder_stop_args` stops a recorded ue-run session holding the RemoteControl
  port; use it only for a session started for this task.

Commands can also emit operation-specific failure statuses such as `stop`,
`prepare`, or recording errors. Treat `ok: false` or a nonzero exit as an
incomplete operation even when its status is not listed above. Report the
returned `error`, `step`, or `detail`, any completed actions, and retained
process/artifact state. Use the supplied `remediation` and recovery arguments
within the requested task; if they are absent, identify the missing prerequisite
instead of inventing a command or interpreting an unfamiliar status as success.

Launch enables required plugins transiently when their project entries are
absent. If a required plugin is explicitly disabled, first preview the exact
project change with `prepare` and inspect `proposed_changes`. After approval for
that change, rerun with the same project/options and `--apply`:

```shell
python <skill-dir>/scripts/ue-run.py prepare --project <file> [--editor | --recording] --json
python <skill-dir>/scripts/ue-run.py prepare --project <file> [--editor | --recording] --apply --json
```

After successful setup, rerun the original authorized operation. If approval is
declined or applying setup fails, report the blocker. If the same blocker
persists after the change, inspect the new result rather than repeat the same
edit or bypass an explicitly disabled plugin.

## Follow-on commands and safety

Use subcommand `--help` for advanced flags.

```shell
python <skill-dir>/scripts/ue-run.py viewpos --map <content-path> --json
python <skill-dir>/scripts/ue-run.py move-camera --map <content-path> --x X --y Y --z Z --pitch P --yaw Y --roll R --json
python <skill-dir>/scripts/ue-run.py input-lock --map <content-path> [--unlock] --json
python <skill-dir>/scripts/ue-run.py screenshot --session <session-id> --resolution WxH --json
python <skill-dir>/scripts/ue-run.py stop --session <session-id> --json
```

- Never launch game mode without a project or pass a map without a project.
- Never kill Unreal by process name; use session-aware `stop`.
- Session records live in the project's `Saved/ue-run/sessions/` or, for an
  engine-only launch, the checkout's ignored `Engine/Saved/ue-run/sessions/`.
  Launch fails before starting Unreal if that directory is unwritable. Keep
  the absolute path from `launch.session_file` in JSON or `session-file` in
  text output. `--session` accepts that path or the ID of an inspectable live
  process. Use the path when Unreal has already exited or process enumeration
  cannot read its command line.
- A process this environment cannot inspect is never treated as exited; `stop`
  and launch cleanup report it as running rather than claim success.
- Use `viewpos`, not a camera move, to discover position.
- Never rescale images to make comparison dimensions match.
- Keep raw `--launch-args` advanced. Do not override script-owned
  RemoteControl, plugin, encoder, keyframe, or log arguments.
- Pass user output paths only through `--output`, never through console commands.
