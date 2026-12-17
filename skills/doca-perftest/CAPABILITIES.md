# DOCA Perftest: capabilities

What the tool measures, which backends and memory types it supports, and what it does not do. Source: [DOCA Perftest, DOCA 3.5](https://docs.nvidia.com/doca/archive/3-5-0/doca-perftest/index.html).

## Metrics

| Metric | Flag | Notes |
|---|---|---|
| Bandwidth | `-m bw` | Reported per device, node and test in multi-node mode. |
| Latency | `-m lat` | Mode matters (`--lat_mode`): `full_round_trip` (default) reports RTT/2; `one_way` measures requestor-side post-to-send-completion time. Neither is a clock-synchronized endpoint-to-endpoint one-way latency. |
| Message rate | (bandwidth/latency runs report it) | For small messages the rate, not the bandwidth, is the limit. |

## Verbs

- `-v write` (RDMA write) and `-v send` are the primary verbs.
- Atomic verbs: the 3.5 guide shows `-v atomic_fa` (fetch-and-add) and `-v atomic_cs` (compare-and-swap); check its "Atomic Verbs" section or `doca_perftest -h` for the full set on your release before relying on others.
- Multi-verb operations: `--operations <verb>:<size>,...` (for example `--operations write:65536,atomic_fa:8,atomic_cs:8`) runs several verbs in one test. The reported number is a mix, so do not compare it with a single-verb run.

## Transports

- `-c RC` (reliable connection) is the default in the guide's examples. Check the guide for the other transports this release supports.

## Drivers

| Driver | Flag | Requires | Behavior if missing |
|---|---|---|---|
| IBV | `-r ibv` (default) | libibverbs (DOCA-OFED or upstream rdma-core) | Always present. |
| DV | `-r dv` | DOCA Verbs package | Tool exits with an error; does not fall back. |

## Memory types

- `host` (default), `nullmr`, `device`.
- CUDA: `cuda` / `cuda_auto_detect` (recommended; equivalent spellings of auto-detect, which tries Data Direct → DMA-BUF → Peermem), `cuda_peermem`, `cuda_dmabuf`, `cuda_data_direct`. Needs CUDA and the matching kernel path. The `--cuda <gpu-id>` option is deprecated syntax for auto-detect; see `TASKS.md ## select-memory`.

## Engines

- Default CPU-driven engine.
- `--engine gpunetio`: GPU-initiated data path (CUDA kernels post WQEs, ring doorbells, poll CQ). Write verb only, unidirectional only, needs `-r dv`, CUDA memory and a Volta+ GPU.

## Traffic shapes

- Directions: unidirectional (default), bidirectional, dual unidirectional.
- Patterns (multi-node): one-to-one, one-to-many, many-to-one, all-to-all (including variable per-pair message sizes from a file), bisection, ring.
- Per-iteration sync (lock-step) and peer shifting exist for synchronized and fabric-level tests; read their limitations in the guide before using them.

## Orchestration

- Auto-launch of the remote server over passwordless SSH (CLI only).
- Multi-node runs use OpenMPI bundled with DOCA. A JSON scenario defines many tests in one file.
- Structured JSON output to stdout and a non-interactive mode (`--non_interactive`) exist for CI; performance thresholds (`--bw_threshold <Gbit/s>` fails if average NIC bandwidth is below it; `--lat_threshold <usec>` fails if the worst NIC median latency exceeds it; both default to 0 = disabled) can fail a run.
- Results file: `-j <file>` (CLI) or `"outputFile"` (JSON scenario); `-j` with no file uses the default path in the guide. The report carries a `versionInfo` block with the schema and DOCA Perftest version.

## Not supported or not in scope

- Not a replacement for DOCA Bench, which measures DOCA library APIs rather than raw RDMA verbs.
- Does not install drivers, firmware or DOCA. Use `doca-setup`.
- Does not measure application end-to-end throughput.
- GPU-initiated RDMA from the user's own code is covered by `doca-gpunetio`.

## Known limits to state with any number

- Results depend on core and NUMA placement, MTU, message size and queue-pair count. Report all of them.
- Client and server must run the same version.
