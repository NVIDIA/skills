# Sources and output validation

## Sources

Use the [published AFX 3.0 guide](https://docs.nvidia.com/maxine/afx/3.0.0/index.html) and the
selected package's public headers, feature declarations, sample source, build files and README. Read
the installed version and architecture; do not assume another release's examples apply.

A guide explains intended use; public declarations and matching call sites establish what the
selected package exposes. Report conflicts and ask for the missing release evidence rather than
choosing a convenient version. Do not fabricate declarations or treat CMake acceptance as
compatibility proof.

## Host permission checks

Use the tools and permissions actually available. A no-change request permits read-only inspection
and proposals. Keep original files, SDK headers and the skill bundle unchanged during SDK work. Use
separate application, build and output locations. Inspect only relevant files and named variables,
never whole environments or credential stores. Do not put secrets or private audio in shared logs.

## Smoke test

Run a smoke test when setup or processing verification is requested and its execution is in
scope. For smoke-test-only work, use one small representative input set with required companions
and requested stream count. For a full processing workload, validate the requested inputs; a
separate preflight must fit the user's limits and never replaces that workload. Build/load/config
checks without requested audio processing verify their own stage. Keep fresh output, command,
working folder, process status and relevant SDK log together.

A staging or build result is useful without a GPU, but it is not a processing pass. If a
prerequisite or required check is unavailable, name it, leave that stage unverified and stop
dependent processing. Stop on failure; retain the evidence for troubleshooting.

## WAV inspection and output contract

Before processing, use an available compatible reader to inspect rate, channels, encoding, frame
count and duration, and decode the data for empty or nonfinite samples. Check these against the
selected model and sample. A filename or header alone does not establish valid sample data. Do not
install a reader or convert audio silently.

After processing, inspect that run's fresh output in the same way. Check its rate, channels and
duration against the sample's final-frame, padding and effect-latency behavior. Super-resolution may
change rate and frame length. Do not invent a duration tolerance when the expected rule is unknown;
report the measured values and leave duration verification incomplete. Do not declare the
output fully verified or feed it to a dependent stage until the missing rule is established.

Empty or nonfinite data fails. Silence and full-scale samples are observations, not proof of
success, clipping damage or perceptual quality. Keep structural WAV checks, SDK execution and
listening or quality measurements separate.

The documented portable sample input is mono, basic-header signed 16-bit PCM or 32-bit float WAV.
A `.wav` extension does not establish that encoding. The supplied readers reject
`WAVE_FORMAT_EXTENSIBLE`; the SDK API itself takes floats, not WAV containers. Extra decoder cases
in one reader are not proof that every sample/version supports that input end to end. Check the
selected reader before promising 24-bit, multichannel or extended-header input.

For a rate-only superres transition, output sample count should scale with the queried rate ratio
for the same represented duration, subject to the effect/sample's documented padding and latency.
Inspect short final frames separately; a writer may trim using an input-sample count even when
output frames are larger. Record observed counts and route a confirmed writer defect to dev rather
than relabel the output or waive the mismatch. No universal duration tolerance is specified here.

### SDK execution evidence

Read the sample's error handling and record the actual process return. Identify the messages and
status checks in its model-load and processing failure branches, then inspect this run's log for
those failures. Use the selected sample's actual messages rather than an assumed universal pattern.
An absence of matching error text does not prove success. Exit zero cannot override a required SDK
failure or prove unlogged calls succeeded. A wrapper may swallow an exit code; check what it reports.
When using exit status plus inspected error propagation as indirect evidence, say so.

Before a new run, inspect whether its helper propagates the executable's status. If the Windows
helper does not, use the documented `effects_demo.exe -c "<config-path>"` invocation with the matching
runtime environment and capture that process's status directly. Keep the config and fresh output
paths from Plan. A new invocation cannot recover a past run's missing exit status; label that
evidence unavailable instead of rerunning processing merely to reconstruct it.

A prior output or another run's log cannot validate this run. A readable WAV does not replace
missing model-load or processing evidence. For an existing integrated application, use its
documented readiness check.

## Report

Use [the sample-run report](../SKILL.md#5-report) for the result, audio settings and verification
level. For a handoff, add the next action and only the relevant command/log excerpt. Keep full local
evidence available; do not repeat the entire checklist in each reply.
