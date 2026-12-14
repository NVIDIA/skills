# Nsight Graphics for Unreal targets

NVIDIA Nsight Graphics is a frame debugger and GPU profiler. This skill's timing
scripts measure what a pass costs; its Nsight workflow explains why it costs
that — per-draw state, per-shader register pressure and occupancy, SASS, and
hardware counters sampled on the GPU.

Prefer its MCP server when the installed build includes one; register it with
the current agent if needed. Install or update from
<https://developer.nvidia.com/nsight-graphics>. If MCP is unavailable, use the
[CLI fallback](nsight-cli.md) for capture, replay and exported GPU Trace metrics.

This reference describes what Nsight can do for an Unreal target and the
behaviour that does not change between releases. It deliberately does not
restate the server's schema — tool names, parameters, defaults, and query
selectors move within a product release, so read them from the live catalog
rather than from here. Detailed inspection queries below assume MCP.

## When to reach for Nsight

| Question | Path |
|---|---|
| What does this pass cost in one frame? | `profilegpu_log.py capture` |
| Is the cost stable, or did it regress? | `utrace_gpu.py capture` |
| Which draws inside the pass are expensive? | GPU Trace |
| Why is this shader slow — registers, occupancy, divergence? | GPU Trace shader profiler |
| What state produced this pixel? | Frame capture, then replay |
| Why did the GPU hang or fault? | Crash-dump analysis of an Aftermath dump |

Use the timing scripts while the question is "how long". Follow this Nsight
workflow when the question becomes "why", and state the diagnostic question
before capturing — a GPU Trace perturbs the target and costs far more than a
`ProfileGPU` frame. Launch/attach and counter-permission troubleshooting also
belong here and do not by themselves require collecting a new capture.

## Driving the MCP server

The catalog is self-describing and tiered: list the tool families, drill into the
one that matches the work, then load a specific tool's schema immediately before
calling it. Never call from a remembered signature, and never treat a reported
tool count as a compatibility check.

The families cover capture, replay, GPU Trace, crash dumps, and opening an
artifact in the desktop UI. Which one you want follows from the table above.

Check that diagnostics and timeline results are complete before reporting totals
or declaring a trace healthy.

## Launching an Unreal target

Launch through Nsight; it can only attach to processes it injected. Use `ue-run`
preflight to resolve a visible game launch without starting Unreal:

```shell
python <ue-run-dir>/scripts/ue-run.py preflight --mode game --visible --engine-root <root> --project <uproject> --map <content-path> --resolution <WxH> --rc-capability input --json
```

Require successful preflight. For MCP, give `launch.argv[0]` as the executable
and the remaining entries as individual arguments, using `resolved.engine_root`
as the working directory. Preserve the generated RemoteControl arguments. Add
`--rc-capability camera` to preflight if camera movement is needed; capabilities
must be granted at startup. Frame capture needs a visible window and presents.

After Nsight starts Unreal, use `ue-run` with `--pid <target-pid>` for camera,
input-lock and screenshot operations. Preflight does not perform these actions.
Allow enough connection time and capture delay for map load, RemoteControl
liveness and setup. Before the trigger:

- Compare the effective RHI and rendering settings with the requested state.
  Restore runtime-changeable settings through Remote Control, then verify they
  took effect. Relaunch for startup-only changes. If a tool restriction prevents
  restoring the requested state, report the blocker before capturing.
- Finish camera setup, then lock input while the agent owns the view.
- Verify the scene and camera with a checkpoint screenshot; check the target
  resolution separately.

Unlock input when returning control. Choose explicitly whether the target
survives capture, and terminate only when authorized. Preserve requested rendering
features if capture fails; report the failure rather than changing them.

## Nsight artifact locations

Choose one absolute run directory before generating any captures or exports.
Use a user-specified destination when supplied. Otherwise use the parent of
the `.uproject` in `resolved.project` from preflight, or the known project for
an offline investigation.

| Available context | Default run directory |
|---|---|
| Unreal project | `<ProjectDir>/Saved/NsightCaptures/<timestamp-and-id>/` |
| Engine checkout without a project | `<EngineRoot>/Engine/Saved/NsightCaptures/<timestamp-and-id>/` |

If an existing-artifact investigation has neither context, request an explicit
destination before generating files. In-place inspection can proceed without
an output directory. Keep existing source captures and dumps where they are.

Direct new frame captures, GPU traces, replay images, checkpoint screenshots,
metric exports, and command logs to the run directory. Use the output path
supported by the installed tool's live schema or CLI help. If the selected
tool cannot direct an output, check the other route for a destination option.
When the tool requires a vendor-managed location, confirm where it will write,
then collect finalized evidence in the run directory and report its path.

## Epic Games launcher and the EOS overlay

Launch the Unreal executable through Nsight when possible. If it requires Epic
Games Launcher, close the existing game and launcher, then restart that chain
through Nsight; verify the Unreal child is injected.

MCP launches can still block if an unrelated Epic Games Launcher is running, even
in automated mode. If MCP offers no bypass, use the capture CLI with
`--no-block-on-interfering-application` to launch the Unreal executable.

Nsight normally suppresses the separate Epic Online Services (EOS) overlay hook,
`EOSOVH-Win64-Shipping.dll`; an overlay load-failure warning alone is not a capture
failure. Check EOS logs and loaded modules, including with
`UnrealEditor.exe -game`. Use a normal launch as the baseline; `--passthrough`
can still suppress the overlay.

## Capturing a frame

A frame capture produces an `.ngfx-capture` file: a recording of one frame's API
calls, complete enough to replay later on the same machine.

The default trigger is a manual hotkey, which requires a human at the keyboard.
Unattended work needs a timer or frame-index trigger instead.

Two ordering facts matter. The MCP launch call returns as soon as the process
starts, well before the trigger fires, so wait for the capture rather than assuming it
exists. And the wait returning does not prove the file is finalized — require a
nonzero size that stays stable across samples before opening it.

Only one of frame capture and GPU Trace can be injected into a process, so decide
which question you are answering before launching.

## Replaying a capture

Replay is how you inspect a captured frame, and it has two modes.

**Offline** is the default and covers most questions: capture metadata, the event
tree, object inventories and properties, resource descriptions, and shader source
and bytecode all read without replaying anything.

**Online** actually re-executes the frame on the GPU, and only it can give you
live texture and buffer contents, geometry, and replay timings. Going online
takes about a minute and asks for confirmation, so do not do it speculatively —
reach for it when an offline read has already told you which draw or resource you
need to look at. If a read fails because it requires online replay, satisfy that
first and retry the original read rather than substituting a different one.

Replay acts on whichever capture is currently open, rather than taking a capture
id per call, so close the current one before opening another.

One replay query — dynamic shader accesses — is expensive enough to cause a
device-lost. Reach for it deliberately.

If online replay fails during D3D12 heap/resource reconstruction, preserve the
capture and error rather than repeating equivalent recaptures. Close the owned
replay session and check `ngfx-replay --help` for `--no-capture-replay-memory`.
If supported, try it once on the same capture via CLI with a short loop count
and a process timeout. It disables address recreation (`RecreateAtGpuva`); use it
as a targeted workaround, not a default. Preserve RT and NGX/DLSS/RR settings;
retain arguments and logs. Require all requested iterations to complete and
compare early/final replay images with the capture before accepting results.
Record CLI recovery separately from failed MCP replay. A heap-reopening warning
alone does not establish the failure's cause.

## Reading counters with GPU Trace

A GPU Trace produces an `.ngfx-gputrace` file. Unlike a frame capture it is not
replayable; it is a timeline of GPU work with hardware counters sampled alongside
it.

Collection needs exactly one stop condition — a frame count or a submit count,
not both. A wall-clock duration is available as a safety cap but cannot be the
only thing that ends a trace.

Counters are organised into named metric sets that differ per GPU architecture.
Ask the server which sets exist for the target GPU and use one of its names
verbatim. For source-level profiling, enable PC sampling with a metric set that
supports it.

Clock locking perturbs the target, so close unrelated GPU workloads before
collecting. Inspect warnings and notifications before analysis; any warning makes
the trace degraded. Do not present its timings as healthy or silently recollect
with different settings to produce a cleaner number.

Select the frame, device, queue and marker range before querying metrics. Follow
the GPU work under the Unreal marker to its pipeline and dispatched shader before
attributing pass cost.

Shader-profiler queries are range-scoped and stateful — they update the server's
notion of the selected range — so keep queries about the same range together.
Fetching shader code is stateless by contrast; do not attach a profiler range to
a code or SASS lookup.

Report sample counts and the selected range with shader hotspots. Treat them as
investigation leads, since stalls can originate in earlier instructions.

Opening a trace returns a handle unrelated to anything in replay, consumes
significant memory, and should be closed when you are done.

## GPU performance counter permission

GPU Trace and the shader profiler need permission to read NVIDIA GPU performance
counters. If collection or export fails on this prerequisite, stop and give the
user the fix rather than retrying:

> NVIDIA App → **System** → **Advanced** → **Developer** → **Manage GPU
> Performance Counters** → *Allow access to the GPU performance counters to all
> users*. Applying the setting requires administrator privileges.

Background: <https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters>

**Run profiling non-elevated.** The permission is a system policy, not something
an elevated process bypasses. Frame capture and the frame debugger remain
available without it. Do not pin GPU clocks on the user's behalf.

## Shader symbols

Generate shader symbols in Unreal with `r.Shaders.Symbols`. It is startup-only,
invalidates the shader DDC, and writes to
`<ProjectDir>/Saved/ShaderSymbols/<format>/` by default. Plan for the shader
rebuild before asking for a symbolicated capture.

Load symbols matching the captured build and verify source correlation before
reporting an Unreal source line. If unresolved, report the shader identity and
available instruction location.

Across builds, match shader entry-point names rather than hashes — hashes change
when anything upstream of the shader does.

## Handing results back

Nsight can open an artifact directly in the desktop UI, so do not write GUI
navigation prose. What the user still needs is the **locator**:

- **A timeline pass:** give the full marker path, never the leaf name alone.
  Duplicate leaf names are common and a leaf-only search lands on a sibling event
  with a different cost. Tell the user to set the frame selector to the frame
  number — not `-1`, or the metric panels stay empty.
- **A shader:** give the name *and* the hash, with the numbers that matter
  (`reg=34 maxWarps=48`). Shader rows are in the Shader Pipelines tab.
- **A source line:** the hotspot line is the most directly actionable locator
  available — lead with it.

Metrics are range-scoped rather than per-event, and shader instances are not
pre-correlated to markers, so when a finding spans both, provide the marker path
and the shader identity together.

## What Nsight does not tell you

Replay event timings are relative per-event replay cost measured with unpinned
clocks. They are not application frame time and must not be reported as such —
use GPU Trace for application profiling.

Zero register or warp values for a shader instance that never dispatched do not
mean the shader needs no registers. Say the instance was not dispatched.
