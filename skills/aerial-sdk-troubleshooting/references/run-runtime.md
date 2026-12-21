# Runtime Failures

Failures while the Aerial SDK (cuBB) runs, and their fixes. Paths are
relative to the repository root.

## End-to-end test startup order

For the documented end-to-end test, start the components in this order:

1. On the RU node, run `testBenches/phase4_test_scripts/run1_RU.sh` with
   the release guide's RU parameters.
2. On the DU node, run `testBenches/phase4_test_scripts/run2_cuPHYcontroller.sh`
   with the release guide's controller parameters.
3. In a separate DU session, generate `test_params.sh` first with
   `parse_test_config_params.sh <test_case> <host_config> test_params.sh`,
   source it, then run
   `testBenches/phase4_test_scripts/run3_testMAC.sh` with the testMAC parameters.

`test_params.sh` is a generated file, not checked into the repo. Generate it
with `testBenches/phase4_test_scripts/parse_test_config_params.sh` for your
test case and host config before sourcing.

Follow the release's "Running cuBB end-to-end" guide for the parameter
setup and commands. This is a workflow order, not a diagnosis of every
startup failure or a definition of component readiness.
## pyaerial ImportError: libcuphy.so

**Symptom.** `import aerial` fails with
`ImportError: libcuphy.so.x.x: cannot open shared object file` or a
similar RPATH error. The Python module is named `aerial` (not `pyaerial`).

**Cause.** In an editable pyAerial install, the extension's build-tree RPATH
may no longer resolve the cuPHY libraries, or the module and libraries may
come from different builds. A repaired standalone wheel bundles private
libraries and uses package-relative paths; check the wheel installation and
its dependencies rather than applying the build-tree workaround below.

**Fix for an editable install.**

1. Find the directory that holds the library named in the error, then add
   it to the library path:

   ```bash
   find <build-dir> -name '<library-named-in-error>*'
   export LD_LIBRARY_PATH=<dir-from-find>:$LD_LIBRARY_PATH
   ```

   In an integrated build the `cuphy` library is under
   `<build-dir>/cuPHY/src/cuphy`.

2. Use the same build tree for the Python module and the libraries.
   Rebuild both after a CMake option change.

**Verify.** Activate `pyaerial/.venv` with `source pyaerial/.venv/bin/activate`, then confirm `python3 -c "import aerial"` succeeds.

**Source.** `pyaerial/CMakeLists.txt` (extension staging and RPATH), `pyaerial/README.md` (standalone wheels), `cuPHY/src/cuphy/CMakeLists.txt` (`cuphy` library target). The `LD_LIBRARY_PATH` workaround is field experience, not from the release docs.

## nvIPC attach failure

**Symptom.** The L2 process logs `nvIPC attach failed`, or it cannot
connect to the L1 process.

**Cause.** The L1 process must create the nvIPC endpoints before L2
attaches. A stale shared-memory segment from an earlier run can also
block the attach.

**Fix.**

1. Start the L1 (cuPHY) process first. Wait for it to finish its init.
2. Start the L2 (testMAC) process second.
3. If the attach still fails, stop both processes. Remove stale nvIPC
   segments. Start again in the same order.

**Verify.** The L2 log shows a successful attach and the first
`SLOT.indication`.

**Source.** `cuPHY-CP/` runtime logs and nvIPC implementation.

## Cell lifecycle: Config before Start

**Symptom.** A cell start fails, or the log shows a state error for a
cell.

**Cause.** Each cell must receive a Config request and answer with
`CONFIG.response` before it receives a Start request.

**Fix.** Check the message order in the testMAC log. Send Config for the
cell. Wait for `CONFIG.response`. Then send Start.

**Verify.** The cell reaches the running state.

**Source.** `cuPHY-CP/testMAC/testMAC/test_mac_config.yaml` and FAPI message flow.

## SLOT.response is mandatory in every slot

**Symptom.** The L1 reports a timeout or an out-of-sync error after some
slots.

**Cause.** The L2 must send `SLOT.response` in every slot. A missing
response breaks the slot sync.

**Fix.** Check the L2 log for slots without a `SLOT.response`. Fix the
L2-side stall (CPU starvation is a common cause). Do not ignore single
missing responses; they accumulate.

**Verify.** No out-of-sync errors in the L1 log.

**Source.** FAPI specification and `cuPHY-CP/` slot processing.

## CONFIG.response timing

**Symptom.** Cell configuration fails intermittently at bring-up.

**Cause.** The release limitations ask the L2 to wait at least 40 ms
between two `CONFIG.request` messages, so each `CONFIG.response` arrives
first. The L2 can retry a failed `CONFIG.request` for a cell after 1 s. The
testMAC L2 reads its own settings from
`cuPHY-CP/testMAC/testMAC/test_mac_config.yaml`: `cell_config_wait: 20`
(wait for `CONFIG.response`, then 20 ms more), `cell_config_timeout: 2000`,
and `cell_config_retry: 5`. A congested host can cause a timeout.

**Fix.** Reduce other load on the host during bring-up. Check that the
L2 process has CPU cores pinned as the YAML file specifies. If you use an
L2 other than testMAC, check that it waits at least 40 ms between
`CONFIG.request` messages.

**Verify.** Cells configure on the first attempt.

**Source.** Release notes "Limitations" (`CONFIG.request` spacing and retry); `cuPHY-CP/testMAC/testMAC/test_mac_config.yaml`.

## nvIPC buffer pool full

**Symptom.** The log reports `ipc buffer pool full` or message drops
between L1 and L2.

**Cause.** The consumer is slower than the producer. Buffers accumulate.

**Fix.**

1. Run the `ipc_dump` tool to see which memory pool is full and which messages are not freed.
2. Check the consumer process for stalls (CPU pinning, logging level).
3. Reduce the nvlog level if logging saturates the consumer.

**Verify.** `ipc_dump` shows free buffers.

**Source.** `cuPHY-CP/` nvIPC implementation and `ipc_dump` tool.

## Transient F08 DL C-plane error

**Symptom.** An `F08` downlink C-plane error appears at start-up, then
stops.

**Cause.** This error is a known transient during bring-up. The C-plane
message arrives before the cell is ready.

**Fix.** No action if the error stops after bring-up and traffic passes.
If it continues, check the cell state order (see Config before Start).

**Verify.** The error does not repeat after the cells reach the running
state.

**Source.** Field experience. Not stated in the release docs.

## False 100% CPU report

**Symptom.** Monitoring shows 100% CPU for a cuPHY thread, but traffic
passes.

**Cause.** Some threads poll by design. The utilization number is
expected, not a fault.

**Fix.** No action. Judge the system by throughput and error counters,
not by CPU percentage alone.

**Verify.** Traffic counters increase and no error counters increase.

**Source.** Field experience. Not stated in the release docs.

## YAML version mismatch

**Symptom.** The cuphycontroller refuses to start and reports a YAML
version error.

**Cause.** The YAML file is from a different release than the binary.
New releases add or rename fields.

**Fix.** Use the YAML file from the same release as the binary. Compare
with the reference YAML files in `cuPHY-CP/cuphycontroller/config/` (for
example the `P5G_GH` files). Update changed fields.

**Verify.** The controller starts and parses the file.

**Source.** `cuPHY-CP/cuphycontroller/config/` reference YAML files.

## PCIe address quoting in YAML

**Symptom.** The controller fails to parse the NIC PCIe address from the
YAML file.

**Cause.** A PCIe address such as `0000:01:00.0` contains colons. YAML
parses an unquoted value in the wrong way.

**Fix.** Quote the address: `nic: '0000:01:00.0'`.

**Verify.** The controller binds to the NIC.

**Source.** YAML parsing rules and cuphycontroller configuration.

## Metrics port conflict (CivetServer)

**Symptom.** The controller fails to start its metrics endpoint, or port
8081 is already in use.

**Cause.** The CivetServer metrics port conflicts with another process.

**Fix.** Set `aerial_metrics_backend_address` in the YAML file to a free
port.

**Verify.** The metrics endpoint answers on the new port.

**Source.** `cuPHY-CP/cuphycontroller/config/` YAML schema.

## Log locations and nvlog levels

**Symptom.** You need to find the error in the logs.

**Fix.**

- The PHY log is `phy.log` in the run directory. Search it for
  `mismatch` and `error`:

  ```bash
  grep -iE 'mismatch|error' phy.log
  ```

- Set the nvlog level in the YAML file or the environment. Use a verbose
  level only for debug runs; verbose logging can slow the consumer (see
  nvIPC buffer pool full).
- The nvlog output path is set in the configuration. Check it before you
  search the wrong directory.

**Verify.** The log line with the first error identifies the failing
component.

**Source.** `cuPHY-CP/` logging configuration and `phy.log` output.
