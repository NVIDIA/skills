# Persistent records for verified sample runs

Create a record only after the native run and required Verify checks succeed. It preserves that
run's evidence for later reuse; it does not perform the SDK or WAV checks itself.

## Location and format

Use UTF-8 JSON at `afx-run-record-<run-id>.json` beside the first output WAV, or at the fresh
record path agreed in Plan. Choose a unique run ID and create the file without overwriting an
existing record, only where filesystem writes are authorized and available. If the directory is
unwritable or local writes are unavailable/out of scope, return the JSON in the response, label
it not saved, and leave automatic reuse unavailable. A record-write failure does not change the
observed SDK/WAV result or justify rerunning processing. Report its path or response-only status.

The top-level JSON object contains:

- `schema_version`: integer `1`.
- `run_id` and `verified_at`: unique run identifier and UTC ISO-8601 completion time.
- `target`: observed OS, architecture, GPU, driver and SDK/package release identities.
- `effect` and `effective_options`: selected declared effect/chain and options actually applied.
- `files`: an array of objects with `role`, resolved absolute `path` and lowercase hexadecimal
  `sha256`. Include every input, selected model, sample binary, runtime library used, the complete
  config file, and each output. Use roles `input`, `model`, `sample`, `runtime`, `config`, `output`.
- `verification`: observed SDK result/evidence and, for each output, rate, channels, frames,
  finite/nonempty-data result, duration and the sample/effect padding/latency rule used. Include
  the local command/log path and identify passed checks rather than inventing unlogged results.

Hash file bytes, not path strings or a normalized subset of config keys. PowerShell
`Get-FileHash -Algorithm SHA256 -LiteralPath <path>` or Linux `sha256sum -- <path>` can supply
these digests. Build the runtime inventory from the selected package manifest and resolved
Core/feature/inference-library paths, plus available module-load evidence for dynamic libraries.
Static import lists alone do not establish every dynamically loaded dependency. If a complete
runtime inventory cannot be established, mark runtime identity unconfirmed and reuse unavailable.
Keep private paths in the local record; redact shared excerpts. If a needed file
or digest is unavailable, mark reuse unavailable rather than writing a successful reuse record.

## Resume

Read the selected record and its retained successful verification. Recompute every listed file
digest and compare the file roles/paths, target, effect and effective options with the current
request. Changed output bytes invalidate old output verification, even if all inputs still match.
Missing files, incomplete/unreadable records, unknown schema versions, changed or uncheckable
identities mean no reuse: retain the old evidence, create fresh output and repeat affected checks
within the current request. Do not edit old digests to make a changed run appear unchanged.
