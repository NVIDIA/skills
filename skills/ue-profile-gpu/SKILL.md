---
name: ue-profile-gpu
description: Measure and investigate Unreal Engine GPU cost, regressions and hitches. Use profilegpu_log.py for a single frame or a saved ProfileGPU log, and utrace_gpu.py for multi-frame GPU capture or analysis of a saved UTrace with UnrealInsights. For live timing both tools send RemoteControl HTTP/JSON requests to a running Windows Unreal session with capture enabled at startup. For shader register pressure, occupancy, attach failures or performance-counter permissions, use the bundled Nsight Graphics workflow. Live Nsight capture uses ue-run preflight and launches through Nsight for injection. Saved artifacts can be analyzed offline. CPU cost, builds and standalone session management are outside the profiling workflow.
license: CC-BY-4.0 AND Apache-2.0
metadata:
  author: Kevin Myers <kmyers@nvidia.com>
  domain: graphics
  tags:
    - unreal-engine
    - unreal
    - ue5
    - gpu-profiling
    - performance
    - graphics
    - nsight
user-invocable: true
allowed-tools: PowerShell, Bash
permissions:
  - file_read
  - file_write
  - env
  - network
---

# Unreal Engine GPU profiling

Measure where GPU time goes, interpret saved profiling artifacts, and use the
bundled Nsight workflow when the question turns from how long to why.

**Use this when** someone asks what a render pass costs, which passes got more
expensive, where GPU time is going, or whether a GPU regression is real. Also use
it for existing ProfileGPU logs or UTrace files, shader register pressure and
occupancy, Nsight launch/attach problems, and GPU performance-counter permissions.

**Not this skill:** CPU or game-thread cost; compiling shaders or targets;
standalone requests to launch or stop a session, which belong to `ue-run`.

**Requirements depend on the path.** Live timing capture needs a running Windows
Unreal session with the capture capability granted at startup. Saved ProfileGPU
logs need no live session or engine installation. Saved UTrace analysis needs a
compatible UnrealInsights executable, but no running Unreal session. Nsight
investigations need the appropriate installed Nsight tools; live capture launches
the target through Nsight, while existing-artifact inspection follows the bundled
reference's requirements.

The timing paths report GPU cost, not CPU cost. Inclusive scopes contain their
children and async GPU queues can overlap, so never add arbitrary rows or
independent queue totals together as a frame time.

## Choose the profiling path

| User intent | Path | Prerequisite |
|---|---|---|
| Costs and hierarchy in one representative frame | `profilegpu_log.py capture` | Live session with startup capture capability |
| Hitches, distributions, percentiles, or matched benchmark regions | `utrace_gpu.py capture` | Live session with startup capture capability |
| Interpret an existing ProfileGPU log | `profilegpu_log.py parse` | Saved log; no live-session preflight |
| Analyze a finalized local or downloaded UTrace | `utrace_gpu.py analyze` | Saved trace and compatible UnrealInsights; no live session |
| Shader diagnosis, Nsight attach or counter-permission problems, frame state, or GPU faults | [Nsight workflow](references/nsight-for-unreal.md) | Read the reference, then select live capture or existing-artifact analysis |

The normal live workflow assumes the target game/editor session was launched
by the `ue-run` skill with launch-time `--rc-capability capture`. That transient
grant allows `KismetSystemLibrary.ExecuteConsoleCommand`; it is fixed when the
process starts and does not modify project configuration. Both capture tools
attach to that session and never launch or stop Unreal themselves.

For live Nsight capture, resolve the intended launch with `ue-run` preflight,
then launch through Nsight so it can inject into the target. An already-running
Unreal process is not a prerequisite for this path. Preserve existing user
sessions unless replacing or closing them is authorized. Preflight does not
create a managed session record; identify the Nsight target by its returned PID
and follow the reference's ownership and cleanup rules.

## Direct single-frame workflow

1. Launch or attach to a game-mode session with `ue-run`.
   - Use game mode for profiling automation.
   - Pass the intended project, map, and resolution to `ue-run`.
   - Confirm launch JSON `rc_capabilities` includes `capture` (not the removed
     `remote-console` output).
   - If a later visible-session input lock is needed, launch with `--rc-capability input`.
     Camera takeover requires both `--rc-capability camera` and
     `--rc-capability sequence`.
2. Run:

```shell
python <skill-dir>/scripts/profilegpu_log.py capture \
  --project C:\path\Game.uproject \
  --map /Game/Maps/Main
```

3. Consume stdout JSON first. The JSON includes:
   - `status`
   - `artifact_dir`
   - `project`, `map`, `rc_host`, `rc_port`
   - `log_path`
   - `profile.blocks[]`
   - `profile.top_exclusive[]`
   - `profile.top_inclusive[]`
   - `filters{}`
   - `diagnostics.clock_before`, `diagnostics.clock_after`
   - `diagnostics.frame_limits`
   - `diagnostics.viewpos`
   - `diagnostics.warnings[]`
4. Report the top exclusive and inclusive timings, the log path, the artifact
   directory, clock readings, and any warnings. Apply the interpretation check
   below before deriving a total or frame percentage.

**Interpretation check.** Establish the frame or region, queue, units, and
inclusive/exclusive meaning of every row. Only sum scopes whose intervals are
known to be disjoint on the same queue; never count an inclusive parent together
with its children. Queue durations can overlap and must not be added as elapsed
frame time. Use a measured frame interval from that same capture as the
denominator for a frame percentage, not a sum of the selected rows.

For example, suppose a capture reports this hierarchy and overlap:

```text
Measured frame interval: 10 ms
Graphics queue
  Frame                  10 ms inclusive
    BasePass              4 ms inclusive
      MaterialDraws       2 ms
AsyncCompute queue
  AsyncWork               3 ms, overlapping graphics work
```

`4 + 2 + 3 = 9 ms` is not a valid combined cost: the 2 ms is already inside
BasePass, and the async work overlaps graphics work. Report BasePass as 4 ms
inclusive and AsyncWork as 3 ms on its own queue. BasePass's duration is 40% of
the measured 10 ms interval; that does not establish a 40% frame-time saving if
the pass were removed. If the user supplies only pass names or values without
the hierarchy, overlap evidence, or measured frame interval, ask for the capture
and keep the individual timings separate until those relationships are known.

`capture` sends these console commands through RemoteControl:

```text
r.VSync
r.VSync 0
t.MaxFPS
t.MaxFPS 0
r.ProfileGPU.ThresholdPercent 0
r.ProfileGPU.ShowLeafEvents 1
r.ProfileGPU.UnicodeOutput 0
ProfileGPU
r.VSync <prior>
t.MaxFPS <prior>
```

The bare `r.VSync` and `t.MaxFPS` commands read each prior value from the
console echo in the project log, because the `capture` grant only allows
`ExecuteConsoleCommand`. Both are restored after the profile block arrives or
the capture fails. `diagnostics.frame_limits` records each prior value, its
`LastSetBy` source, and whether it was restored. A restored value reports
`LastSetBy: Console`. If a prior value cannot be read, that cvar is still set
to 0 for the capture, stays 0 afterwards, and a warning says so. The
`r.ProfileGPU.*` display settings are not restored.

Use `--event <substring>` repeatedly to add filtered result groups, `--queue`
to limit to a queue such as `Graphics`, `--top N` to change summary length, and
`--root <wildcard>` to set `r.ProfileGPU.Root` before capture.

### Direct-capture artifacts

The capture command writes these files under `--output-dir`:

- `result.json` — full machine-readable result.
- `summary.md` — short human-readable top timing report.
- `raw-profile-log-slice.txt` — the log text written after the trigger that
  contained the parsed ProfileGPU table.
- `commands-sent.txt` — the exact console commands sent through RemoteControl.

If `--output-dir` is omitted, artifacts are written under:

```text
<ProjectDir>/Saved/ProfileGPUCaptures/<timestamp>/
```

### Parsing existing ProfileGPU logs

Use the parse path for archived logs or failed captures where a log already
exists:

```shell
python <skill-dir>/scripts/profilegpu_log.py parse <Project>/Saved/Logs --json
python <skill-dir>/scripts/profilegpu_log.py parse <Project>/Saved/Logs --event ReflectionsResolve --sort exclusive
```

Passing a directory uses the newest `*.log` beneath it. By default only the last
profile block per queue is reported; add `--all-frames` to include every block.
Parsing prints to stdout without generating files.

### Direct-capture notes

- `ProfileGPU` captures one frame and prints a `LogRHI` table. Treat it as a
  single-frame timing snapshot unless the user explicitly asks for repeated
  captures.
- The parser reports both exclusive and inclusive times. A parent scope's
  inclusive time can include children and may overlap async work on another
  queue, so do not add rows together as a frame total.
- If `capture` returns `status: error`, read `diagnostics.warnings[]` first.
  Common causes are no reachable RemoteControl server, console execution not
  allowed by RemoteControl settings, or no new `GPU Profile for Frame` block in
  the project log before timeout.
- If a pass is absent from the table, report that it was not present in the
  captured ProfileGPU output. Do not claim the pass did not run unless another
  source confirms pass presence or absence.

## Optional multi-frame UTrace workflow

Launch or attach to a stabilized game-mode session, then run:

```shell
python <skill-dir>/scripts/utrace_gpu.py capture \
  --project C:\path\Game.uproject \
  --map /Game/Maps/Main \
  --engine-root C:\path\UnrealEngine
```

The defaults are a 30-second warmup followed by one named 30-second measured
region. Override them with `--warmup-seconds` and `--duration-seconds`; use
`--warmup-seconds 60 --duration-seconds 60` when the project protocol calls for
the longer 60/60 aggregate benchmark. The tool analyzes automatically unless
`--capture-only` is present.

The capture path disables VSync and the frame-rate cap before warmup, matching
the direct path, and restores their prior values after `Trace.Stop` and the
channel restore, including after a failed capture. Add `--preserve-frame-limits`
when fixed pacing is intentionally part of the test. Use repeated `--console-command` for other pre-warmup setup
(these are not restored),
`--event <substring>` for ORed event filters, `--queue <wildcard>` for queue
filters, and `--top N` for summary length. `--sort` orders the per-queue
`events` arrays by inclusive or exclusive total or p95; the headline
`top_exclusive` and `top_inclusive` lists are always ranked by their own metric,
so read those for a ranking and `--sort` only when walking a full queue.

Use the default minimal channels for normal GPU measurement:

```text
gpu,frame,bookmark,screenshot,region
```

Use `--trace-preset full` for the broader diagnostic preset equivalent to:

```text
default,stats,task,rendercommands,rhicommands
```

Repeated `--trace-channel` values add project-specific channels to either
preset. More channels increase trace size and overhead, so do not use the full
preset without a diagnostic reason. The listed preset is the requested set;
UE can retain read-only or dependency channels such as `cpu` and `log`. Use
`capture.actual_enabled_channels` and the lifecycle log as the authoritative
set recorded by that engine build.

### Capture protocol and trace ownership

Before each variant or run:

1. Stabilize the project, map, camera, resolution, scalability, renderer
   settings, workload, and GPU power/clock conditions.
2. Use a unique artifact directory, trace filename, and region name. The tool
   generates these when the caller does not provide them.
3. Let warmup finish before the writer and measured region start.
4. Preserve a sidecar PNG from `ue-run` in the capture directory when visual
   comparison evidence is required. The UTrace capture also requests an embedded
   `Trace.Screenshot` immediately before the measured region unless
   `--no-screenshot` is used.
5. Wait for `Trace.Stop`, a nonempty trace, and three stable file-size polls
   before analysis. Do not analyze a trace that is still being written.

The script sends `Trace.Status` first and refuses to start when the session is
already tracing. It considers itself the owner only after the new
`Trace.File` success marker identifies its requested filename. Its `finally`
path closes an open region and sends `Trace.Stop` only when that ownership was
established. After the no-active-trace preflight it snapshots the enabled trace
channels, temporarily isolates the selected preset, and restores the original
channel set in `finally`. Never work around an ownership refusal by stopping or
changing the existing trace unless the caller explicitly owns it.

### Analyze an existing trace

Use the analysis-only path for archived, packaged, remote, or externally
captured traces after copying them to a path visible to the caller:

```shell
python <skill-dir>/scripts/utrace_gpu.py analyze C:\captures\run.utrace \
  --engine-root C:\path\UnrealEngine \
  --region ExactRegionName
```

Omit `--region` to analyze the full exported event extent. Region selection is
exact: quotes, commas, newlines, and wildcard characters are rejected. Supply
`--insights-exe` to override engine-root resolution. Use `--project <uproject>`
to associate an archived trace with its project and use that project's `Saved`
directory. For a standalone trace and a standalone Insights executable, supply
`--output-dir` if neither belongs to a known project or engine checkout.

The analyzer deliberately does not decode the binary `.utrace` format in
Python. It runs the engine's supported headless UnrealInsights exporter using
`-OpenTraceFile`, `-NoUI`, `-AutoQuit`, and a response file passed through
`-ExecOnAnalysisCompleteCmd`. The exporter is a prerequisite for trace analysis.
On Windows, the resolver looks in `Engine/Binaries/Win64` for `UnrealInsights.exe`
or its architecture-specific name, such as `UnrealInsightsarm64.exe`. If it is
missing, report the expected path and ask for a compatible executable. Once one
is available, resume analysis with `--insights-exe`.

### UTrace results and interpretation

Stdout is canonical JSON with `schema_version: 1`. Results are grouped by GPU
queue and timer name. Every aggregate includes occurrence count and inclusive
and exclusive total, minimum, mean, median, nearest-rank p95, and maximum in
milliseconds. Totals and counts are also normalized per complete Rendering
frame when the exporter exposes frame pseudo-tracks.

Occurrence statistics answer how expensive one invocation was. Totals answer
how much time all invocations contributed during the selected interval.
Per-rendering-frame totals and occurrences normalize captures with slightly
different frame counts. Keep every GPU queue separate; an async queue can
overlap the graphics queue.

The analyzer uses the exact region bounds reported by UnrealInsights and:

- Excludes GPU events that only partially intersect a boundary.
- Counts only Game and Rendering frames wholly contained in the interval.
- Computes exclusive time from immediate-child interval unions on the same
  queue.
- Reports first-versus-last-decile Rendering-frame duration drift as a
  diagnostic. It does not impose a generic 5% pass/fail gate.
- Falls back to region GPU aggregates with null frame metrics and a warning
  when an older Insights exporter does not expose frame pseudo-tracks.

Compare variants only when settings, camera, warmup, duration, trace channels,
filters, and queue treatment match. Preserve a separate trace and artifact
directory for every run.

### UTrace artifacts

The capture or analysis directory contains:

- `capture.utrace` for a live capture; analysis-only results point to their
  source trace without copying it.
- `result.json` and `summary.md`.
- The raw `timing-events*.csv`, `insights.log`, and `insights-command.rsp`.
- `commands-sent.txt` and `trace-lifecycle-log-slice.txt`.

If `--output-dir` is omitted, capture artifacts go under:

```text
<ProjectDir>/Saved/GPUTraceCaptures/<timestamp-and-id>/
```

Analysis-only output defaults to `<ProjectDir>/Saved/GPUTraceAnalyses/<timestamp-and-id>/`
when `--project` is supplied or the trace is inside a directory tree with a
`.uproject`. Otherwise it uses `<EngineRoot>/Engine/Saved/GPUTraceAnalyses/<timestamp-and-id>/`
when the trace is inside an engine checkout, `--engine-root` identifies one, or
`--insights-exe` points to its standard build output. Pass `--output-dir` to
choose a different location or when the only tool available is an installed
engine and the trace has no project or checkout context. The source trace
stays in place.

Treat missing requested regions, missing GPU events/channels, malformed
exports, nonzero Insights exits, empty traces, and traces whose size will not
stabilize as hard errors. Read `diagnostics.warnings[]` before interpreting a
successful result.

## Nsight captures of UE targets

ProfileGPU and UTrace answer how long a pass takes. When the question becomes why — which
draws inside the pass, shader register pressure, occupancy, SASS, the state that
produced a pixel, or a GPU fault — the answer is a NVIDIA Nsight Graphics capture.
Prefer its MCP server when available; use the reference's CLI fallback otherwise.

Read [references/nsight-for-unreal.md](references/nsight-for-unreal.md) before
starting any Nsight work on an Unreal target. It covers the launch glue UE needs,
the Epic Games Store and EOS overlay workarounds, GPU performance-counter
permissions, trace collection and query selectors, shader symbols, and how to hand
a finding back as a locator.

Do not capture speculatively. A GPU Trace perturbs the target and costs far more
than a `ProfileGPU` frame, so state the question it is meant to answer first.

## Cleanup

The ProfileGPU and UTrace timing scripts do not launch or stop Unreal Engine;
the session belongs to the caller or to `ue-run`. The UTrace tool stops only the
trace writer it verified it started. For a Nsight-launched target, follow the
reference's explicit decision about keeping or terminating that target and
returning input control. Never treat an unrelated running session as owned.
Leave logs, traces, screenshots, and analysis artifacts in place unless the user
asks to remove them.
