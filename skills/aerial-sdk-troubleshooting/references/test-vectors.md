# Test Vector Failures

Failures with test vectors (TVs) in the Aerial SDK (cuBB), and their
fixes. Paths are relative to the repository root.

## Test vector file not found

**Symptom.** A test or the 5GModel generation stops with
`test vector not found` or a missing `.h5` / TV file error.

**Cause.** The TV generation step did not run before the consumer step.
Some flows need TVs generated in advance.

**Fix.** Generate the test vectors first. Then run the step that needs
them. Check the test documentation for the TV name that the test
expects.

**Verify.** The expected TV file exists in the TV output directory.

**Source.** Quickstart guide "Generating TV" chapter.

## Test vector generation requirements

**Symptom.** TV generation fails or cannot start on the host.

**Cause.** TV generation has hard requirements:

- x86 host. Generation is not supported on other architectures.
- At least 64 GB RAM.
- At least 110 GB free disk.

**Fix.** Check the host against each requirement. Move generation to a
host that meets them.

**Verify.** The generation job starts and writes output files.

**Source.** Quickstart guide "Generating TV" chapter (x86 host, 64 GB RAM, disk space).

## MATLAB not available

**Symptom.** The MATLAB-based TV generation path fails with
`matlab: command not found`.

**Cause.** MATLAB is not installed on the host, or not on the PATH.

**Fix.** MATLAB runs on the host, not inside the container. Use the
`aerial_mcore` generation path instead. It does not need MATLAB. If
MATLAB is required, install it on the host and add it to the PATH.

**Verify.** Generation starts without the MATLAB error.

**Source.** `5GModel/` component documentation; quickstart guide MATLAB note.

## Data Lake: stale table after a code change

**Symptom.** Tests read old data after a TV schema or content change.

**Cause.** The Data Lake caches tables. An old table survives a code
update.

**Fix.** Check the controller logs and the affected ClickHouse tables before changing data. For a schema mismatch, the controller reports that the listed tables can be dropped, or `datalake_drop_tables: 1` can be used once; both delete data. When enabled, that setting drops six capture tables on each controller startup. Get the user’s explicit confirmation before dropping data or changing the setting, and restore it to `0` after an approved one-time drop. If a large-table drop does not take effect, the Data Lake chapter documents a `force_drop_table` flag in the ClickHouse data directory; a failed drop may not return an error.

**Before proceeding:** Confirm that the affected ClickHouse instance and the table to be dropped are the intended ones. Dropping a table permanently deletes its data. Confirm that `./ch_data` is the host directory mounted as `/var/lib/clickhouse` by that instance and that `./ch_data/flags` exists; do not guess the working directory. Explain that this flag allows large-table drops and that mode `444` can leave the override in place for subsequent drops. Get the user’s explicit confirmation before creating or changing the flag, running a privileged command, or dropping a table.

For the flag procedure, see the [Data Lake installation documentation](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/data_lake/index.html#installing-clickhouse-for-datalakes). Verify that it matches your SDK release.

Mode `444` follows the documented setup and can leave the override in place for subsequent large-table drops. With mode `666`, the documentation says ClickHouse deletes the flag after one large-table drop. Agree with the user how to remove the override when it is no longer needed; get explicit confirmation before any cleanup or privileged command. Do not treat this as generic cache clearing.

**Verify.** Confirm the approved drop took effect and the controller starts without the Data Lake schema-mismatch error.

**Source.** `cuPHY-CP/data_lake/data_lake.cpp`; Data Lake chapter, installation section (`force_drop_table` flag file).

## Wrong TV for the release

**Symptom.** A test fails on TV content after an upgrade to a new
release.

**Cause.** The TV was generated with a different release. Algorithms and
reference outputs change between releases.

**Fix.** Regenerate the TV with the current release tools.

**Verify.** The test passes with the regenerated TV.

**Source.** Quickstart guide "Generating TV" chapter (TVs not included in release package).
