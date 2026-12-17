# DOCA Perftest: tasks

Source for every flag and behavior: the DOCA 3.5 guide, [DOCA Perftest](https://docs.nvidia.com/doca/archive/3-5-0/doca-perftest/index.html). Run `doca_perftest -h` on the installed binary; the flag set can change between releases.

## point-to-point

Preconditions: same DOCA Perftest version on both hosts, RDMA device visible (`ibv_devinfo` or `ibstat`), passwordless SSH from client to server for auto-launch.

Smoke (auto-launch):

- DOCA Perftest smoke: RDMA write bandwidth; the client auto-launches the server over SSH.
- `doca_perftest -d mlx5_0 -n <server-host-name>`

Equivalent explicit run (use when SSH auto-launch is not configured):

- DOCA Perftest RDMA write bandwidth, server and client started by hand.
- server
- `doca_perftest -d mlx5_0 -N 1 -c RC -v write -m bw -s 65536 -D 10`
- client (--launch_server disable: connect to the hand-started server, do not auto-launch one over SSH)
- `doca_perftest -d mlx5_0 -N 1 -c RC -v write -m bw -s 65536 -D 10 -n <server-host-name> --launch_server disable`

Flags used above: `-d` device, `-N` process count (`-C <core>` to pin), `-c RC` transport, `-v write` verb, `-m bw` metric (`lat` for latency), `-s` message size in bytes, `-D` duration in seconds, `-n` remote host (client only).

Without `--launch_server disable` the client checks whether a server is already running on the target host and connects to it, or auto-launches one over SSH; pass the flag whenever you start the server by hand so the run never depends on SSH.

Results: the terminal prints an aggregated summary. Add `-j <file>` (CLI) or the `"outputFile"` field (JSON scenario) for the structured JSON report (per-connection, per-device and per-test results plus the exact parameters and a `versionInfo` block); `-j` without a file name writes to the guide's default results path.

Done when: both sides report the same parameters and the client prints a bandwidth result. Record the device, verb, size, duration and DOCA version with the number.

## select-driver

- Default: `-r ibv` (libibverbs, always available).
- `-r dv`: DOCA Verbs backend. Needs the DOCA Verbs package; if it is missing the tool exits with an error instead of falling back.

Run the same command with both drivers and compare; state the driver in every reported number.

## select-memory

- `-M host` (default), `-M nullmr`, `-M device`.
- GPU memory: `-M cuda -G <gpu-id>` is the recommended auto-detect form; it is equivalent to `-M cuda_auto_detect` and tries `cuda_data_direct` → `cuda_dmabuf` → `cuda_peermem` in that order. Use `-M cuda_peermem` / `-M cuda_dmabuf` / `-M cuda_data_direct` to force one path. The older `--cuda <gpu-id>` option is the deprecated syntax: it still works (equivalent to auto-detect) but do not copy it into new scripts.

Check that `nvidia_peermem` (or the DMA-BUF path) is loaded before running GPU memory; without it the run fails at memory registration.

## multi-node

Prerequisites: OpenMPI bundled with DOCA on every node, the same binary path on every node, and passwordless SSH.

Use one of:

- **CLI traffic pattern**: `--traffic_pattern` (one-to-one, one-to-many, many-to-one, all-to-all, bisection, ring).
- **JSON scenario**: a file that defines several tests, devices, hosts and patterns; one run produces the aggregate report.

Launch from one host; results are collected to a single report (CLI: a results file; JSON: the scenario report). Use `-h` or the guide section "Common Arguments and Use-Cases" for the exact keys.

Done when: the aggregate report lists every node and every test with a non-zero result. A partial list usually means one node failed to launch. To identify it, compare the node list you passed (`-n` host list or the scenario's hosts) with the nodes present in the report (with `-j`, the per-device / per-connection entries); every expected node with no entry or a zero result is a failed node. For each one, check SSH (`ssh <node> true` without a password prompt), the same `doca_perftest` path and version, and MPI reachability, then re-run a point-to-point test between that node and a known-good node before re-running the whole scenario.

## latency

- `-m lat` with `-v write` or `-v send`. The latency mode is set with `--lat_mode`: `full_round_trip` (default) runs a ping-pong loop and reports RTT/2; `one_way` measures requestor-side time from post to send completion (the responder does not send back), so it is not round-trip and not synchronized endpoint-to-endpoint latency. One-way has extra verb restrictions; check the guide's "Verb Compatibility" table before using it with a verb other than `send`. Never compare numbers from different modes.
- Keep the message size and core placement identical across runs.

## gpunetio

Only for GPU-initiated RDMA through DOCA GPUNetIO.

- DOCA Perftest RDMA bandwidth run with GPU memory, DOCA Verbs backend and GPUNetIO engine.
- `doca_perftest -d mlx5_0 -n <server-host-name> -M cuda -G 0 -r dv --engine gpunetio`

Limits: Write verb only, unidirectional only, needs `-r dv`, CUDA memory, `doca-gpunetio`, and a Volta+ GPU.

## debug

Work the layers in order. Stop at the first failure and fix it before going on. Change one thing per attempt and allow at most 3 attempts per layer. A layer counts as unfixable when 3 attempts have not changed its symptom (same error text or the same result within run-to-run noise), or when the fix needs something outside this skill (an install, a driver or kernel module, firmware or NIC state, another team's process, fabric or switch configuration). Then stop and escalate: route installs to `doca-setup`, hardware or kernel state to `doca-hardware-safety`, version skew to `doca-version`, and anything else to `doca-debug`. Hand over the exact command lines on both sides, the full error output, `doca_perftest` version on each host, and the device name.

1. **Device open fails.** Check the device name (`ibdev2netdev`, `ibv_devices`); another process may hold it (`fuser` on the device node or a stale `doca_perftest`: `pgrep -a doca_perftest`). Before stopping any holder, check who owns it with `ps -o user=,pid=,etime=,args= -p <pid>`; stop it only if it is your own stale run. If another user or team owns it, do not kill it: ask them, or wait.
2. **Client cannot launch server.** Check passwordless SSH to the server, the same binary path and version on both sides, and that the server port is free. Run the server by hand with the same parameters and the client with `--launch_server disable` (see `## point-to-point`) to separate the SSH-launch problem from the benchmark itself.
3. **DV backend error.** Confirm the DOCA Verbs package is installed and that `-r dv` is supported on this device. The tool reports this explicitly; read the message rather than retrying.
4. **GPU memory registration fails.** Check `nvidia_peermem` (or DMA-BUF support) and the CUDA device id.
5. **Numbers are far below line rate.** Check the core and NUMA placement (`-C`), message size (small messages are message-rate bound, not bandwidth bound), queue-pair count (`-q <n>`; add `-H` / `--qp_histogram` to see whether some QPs lag), and whether both ends run the same version. Pass/fail for this layer: derive the expected bandwidth from the link speed and width reported by `ibv_devinfo -v` (or `ethtool <netdev>`) and compare against a prior baseline on the same hardware and parameters when one exists. Treat a large-message bandwidth result that is well below the link's line rate (for example, under roughly half) and below any recorded baseline as a failure for this layer; small messages are judged on message rate, not bandwidth.
6. **Latency numbers disagree between runs.** Confirm the same latency mode, message size and CPU pinning; reboot-free noise sources are frequency scaling and IRQ affinity. Pass/fail for this layer: run the same command at least 3 times with identical pinning, latency mode, verb and message size; treat the spread as acceptable when each run's median latency stays within about ±10% of the median of the runs (or within the variance of a recorded baseline on the same hardware). Larger spread is a failure for this layer.

Exit gate for a debug session: one run with the parameters recorded and a result that matches the expected order of magnitude for the link — determined as in layer 5 (link speed/width from `ibv_devinfo -v` or `ethtool`, or a prior baseline on the same hardware) and, for latency, stable within the layer-6 spread. Name the layer that was wrong. If the session ends on an escalation instead, name the last layer you reached and attach the evidence listed above.
