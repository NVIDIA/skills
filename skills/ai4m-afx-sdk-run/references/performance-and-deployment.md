# Measuring audio performance

Use this only when the user asks about performance. A smoke test is not a benchmark. Read the [AFX
performance and deployment
guide](https://docs.nvidia.com/maxine/afx/3.0.0/WindowsAFXSDK/ReleaseReadiness.html) and the
selected sample's timer.

## Ask what matters

For offline work, ask about whole-file processing time or throughput. For interactive work, ask
about the frame or end-to-end latency budget. Studio Voice HQ and LL use different chunk sizes and
serve different goals; average call time alone is not a fair comparison.

## Keep timings separate

- Initialization: effect creation, model loading and cache work.
- Processing: steady-state `NvAFX_Run` calls.
- End to end: the complete process, including file I/O and startup.

A per-file average cannot establish per-frame latency percentiles. Use actual per-call measurements
when those are requested, and label host-call timing separately from GPU timing.

The guide's real-time factor is audio duration divided by SDK processing time. End-to-end speedup
uses total process wall time instead. Always state the numerator, denominator and timing scope; do
not mix a reciprocal ratio into the same comparison.

Record the input, model, options, frame size, stream count, package and sample versions, GPU, driver
and runtime. For target performance measurements, also report CPU/GPU utilization and GPU memory use
with their sampling scope. Report only measurements actually obtained. The guide's reference results are not
measurements of another release, GPU or N1X target and are not universal acceptance thresholds.

## Read measurements without changing their meaning

Report frame budget, wall time, audio duration and stream count together. For example, 10 seconds
of audio processed in 2 seconds of SDK time is 5x processing real time; if the whole command takes
8 seconds, its end-to-end factor is 1.25x. These are examples, not measured AFX results. On a Linux
batch, say whether the audio duration is one stream's timeline or summed across all streams before
quoting aggregate throughput.

Record the sample count and the measured unit behind each percentile. A percentile over per-file
average Run times is not a percentile over individual frames. Tail latency uses an upper percentile
such as p95; throughput's lower tail uses a lower percentile such as p05. Do not turn the guide's
reference-system results into a guarantee for another GPU, release, N1X or production concurrency.
For a release measurement, agree the workload and acceptance budget first, preserve raw evidence,
and keep startup/model-load/cache costs separate from warm in-process work.

## Quality

Check output validity separately. Claim better audio only from a stated listening test or quality
measurement. Do not infer quality from speed, a file's existence or silence.
