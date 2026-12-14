# Flow benchmarking

Use this reference only after the application passes its normal finite and
visual acceptance checks.

## Tools and preconditions

SDK 5 flow benchmarking uses the measurement tools in
[Holoscan Benchmarks](https://github.com/nvidia-holoscan/holoscan-benchmarks)
under `benchmark_tools/flow_benchmarking/`. Use a user-provided checkout of
that repository or, with authorization, clone it to an absent destination
outside the application checkout. Record its full SHA, then read its
flow-benchmarking README and the runner and analyzer help from that revision.
If that repository is unavailable to you, report benchmarking blocked.

`holoscan build --benchmark` is not this workflow. It runs SDK 4
source-patching scripts from `benchmarks/holoscan_flow_benchmarking/` under
the project root; neither holoscan-applications nor a generated application
has such a directory, and SDK 5 removed that approach. Do not create or copy
those scripts.

1. Run the normal finite application once so compilation and engine
   generation are outside measured trials.
2. Record concise status, hashes of files the instrumentation will touch, and
   the normal build shape.

## Instrument explicit boundaries

SDK 5 graphs record and propagate per-message timing explicitly; the runner
does not change operators or scheduling. Follow the benchmark README for the
C++ `flow_tracking.hpp` and `sdk_flow_tracking.hpp` helpers or the Python
`flow_tracking.py` writer:

- give each source message a unique ID, record operator start and end times,
  carry the trace across each edge, copy it into each fan-out branch, and
  write completed traces at each sink;
- honor `HOLOSCAN_NUM_SOURCE_MESSAGES` and write to
  `HOLOSCAN_FLOW_TRACKING_LOG_FILE`, failing the run when a log write fails;
- keep tracing optional, and compare traced and untraced runs to measure its
  overhead.

Keep instrumentation in a task-owned diff that is removed afterwards unless
the user asked for it as part of the deliverable.

## Run and analyze

Build the instrumented application with the selected mode and language. Run
trials in the environment the application normally runs in. For the container
path, mount the benchmark checkout and a fresh, empty, writable output
directory, and use only their translated container paths. Preview the outer
launch first:

```bash
holoscan run-container <app> <mode> --language <cpp-or-python> \
  --add-volume <benchmarks-checkout> --add-volume <host-output-dir> \
  --dryrun --verbose -- \
  'set -e
   python3 /workspace/volumes/<benchmarks-dir-name>/benchmark_tools/flow_benchmarking/benchmark.py \
     --run-command "holoscan run <app> <mode> --local --no-local-build --language <cpp-or-python>" \
     -r 3 -i 1 -m <messages> --timeout <seconds> \
     -d /workspace/volumes/<output-dir-name>/flow'
```

The outer dry run previews only the container launch; inspect its quoted child
command, then run the same command without the outer `--dryrun`. Always pass
the selected mode through `--run-command`. The runner executes that shell
command from the project root, fails on a nonzero exit, timeout, leftover
process, or a missing, malformed, or empty log, and refuses existing trial
artifacts. It does not check that the application honored the requested
count, so verify the number of completed paths before analysis.

An application that runs on the host, such as a standalone application
without a `Dockerfile`, skips the container launch: run the same
`benchmark.py` command from the application root with host paths, the
application's CLI on `PATH`, and the compatible SDK selected as for its normal
`--local` run. Its `--run-command` already carries `--local`.

Analysis needs no SDK or GPU. Run it on the host from a separate virtual
environment with the analyzer's `requirements.txt`, against the mounted output
directory:

```bash
python3 <benchmarks-checkout>/benchmark_tools/flow_benchmarking/analyze.py \
  -g <host-output-dir>/flow/flow_*.jsonl <label> \
  --avg --max --median --percentile 95 99 \
  --output-csv <host-output-dir>/flow/summary.csv
```

By default the analyzer drops ten warm-up and ten tail records per file and
path; record the retained sample counts in the CSV, and use
`--skip-begin 0 --discard-last 0` only for a short smoke run. Runner and
analyzer short options differ, so check each parser. Preserve raw logs,
`benchmark.json`, console logs, and analyzer output. Report workload,
instances, runs, messages, input, retained samples, trim rules, instrumented
boundaries, aggregation, variability, overhead, hardware, image, SDK, driver,
benchmark-tools SHA, and exclusions.

## Restore and prove normal state

After the run, and also after any benchmark command fails, compare status and
hashes with the baseline and remove only benchmark-attributable changes
without overwriting pre-existing work.
Preview and run the normal build, confirm from its configuration and build
output that tracing is absent or disabled as intended, and rerun the finite
smoke case. If normal source, build state, or smoke behavior is not restored
after this single pass, stop and hand off the exact state to
`holoscan-app-debug-build-run`; do not clear caches or loop speculatively.

Do not turn a benchmark into an accuracy, safety, clinical, regulatory, or
product-wide performance claim.
