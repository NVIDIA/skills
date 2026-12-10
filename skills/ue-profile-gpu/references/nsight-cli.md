# Nsight without MCP

Use the installed CLI when MCP is unavailable. Follow the Unreal preflight,
scene verification, overlay and counter-permission guidance in
[Nsight for Unreal](nsight-for-unreal.md).

Discover the executables in the installed Nsight version and read
`ngfx-capture --help`, `ngfx-replay --help` and `ngfx --help-all` before use.
Use only capabilities that build exposes; MCP parameters do not map directly
to CLI flags.

Use the [Nsight run directory](nsight-for-unreal.md#nsight-artifact-locations)
for generated captures, trace exports, screenshots, reports, and logs. Pass
paths inside that directory to `--perf-report-dir`, `--metadata-screenshot`,
and the installed capture and trace commands' supported output options.

| Task | CLI path |
|---|---|
| Capture a frame | `ngfx-capture` with a timer or frame-index trigger produces `.ngfx-capture`. |
| Inspect a capture offline | `ngfx-replay --metadata`, `--metadata-functions`, `--metadata-objects`, or `--metadata-screenshot <png>` with the capture path. |
| Replay and verify | `ngfx-replay --loop-count <N> --perf-report-dir <dir>` with the capture path produces timing CSVs and capture/replay images. |
| Collect GPU Trace metrics | `ngfx --activity "GPU Trace Profiler" --auto-export` produces `.ngfx-gputrace` and exported metric tables. |

For launch, use the preflight executable and working directory. Serialize the
remaining `launch.argv` entries into the CLI's `--args` command-line string,
preserving Windows quoting and the RemoteControl arguments. Set a capture delay
that allows scene verification. Wait for successful completion and finalized
output; a launched process alone is not a capture.

For GPU Trace, choose a metric set from live help for the target architecture,
an explicit frame or submit limit, and a duration cap. Pass
`--set-gpu-clocks unaltered`; the CLI may otherwise lock clocks by default.
For a local Windows launch, leave the optional `--platform` argument unset;
some builds pass it to Qt and fail before launch. Inspect export formats:
files ending in `.xls` may be tab-delimited text. Preserve marker hierarchy,
frame columns and missing values when reading timings and counters.

Bound replay iterations and process runtime, and compare the early/final replay
images with the captured image. Replay timings are not application frame time.
For D3D12 reconstruction failures, use the targeted workaround in the main guide.
Keep command lines and logs with the artifacts.

The function export lists calls, not their argument values; the object export
is an inventory, not full pipeline state or resource contents. Use the desktop
UI for detailed shader, pipeline, resource and timeline inspection that the CLI
does not expose. `ngfx-rpc` is a replayer UI server, not an MCP substitute.
