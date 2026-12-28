# Environment and Host OS Failures

Host and operating-system failures that block the Aerial SDK (cuBB), and
their fixes. These come from the installation guide troubleshooting chapter
and field reports.

## apt: release file is not valid yet

**Symptom.** `apt update` fails with `Release file ... is not valid yet`
or `invalid for another N hours`.

**Cause.** The system clock is behind the repository metadata timestamp.

**Fix.** Check `date` first. If the clock is wrong, correct it through the
host's configured time service. The installation guide gives this one-time
correction:

```bash
sudo apt-get install ntpdate
sudo ntpdate -s pool.ntp.org
```

Do not run competing NTP and PTP clock services or step the clock during
an active timing-sensitive workload. Check the host time configuration
before changing it. This command does not enable a persistent NTP service.

**Verify.** `date` shows the correct time and `apt update` succeeds.

**Source.** Installation guide troubleshooting chapter (pool.ntp.org one-time correction).

## Disk full during build or data generation

**Symptom.** Builds or test-vector generation fail with `No space left on
device`.

**Cause.** The filesystem used by the failed operation has no available space.
An undersized logical volume is one possible scenario, not a default assumption
about the host.

**Fix.** Identify the affected filesystem with `df -h` and inspect the actual
storage layout with `lsblk` and `lvs`. The installation guide's “How to Resize
the Default LVM Volume” describes an Ubuntu installation example with a
200 GB logical volume on a larger disk. Use that procedure only if the host
has the matching layout and free volume-group extents. Do not assume that
resizing creates space on a full physical disk, or prescribe a fixed increase.

**Verify.** The affected filesystem has sufficient available space and the
failed operation succeeds.

**Source.** Installation guide "How to Resize the Default LVM Volume" (200 GB logical volume example).

## Hugepages not configured after reboot

**Symptom.** The cuPHY controller reports a hugepage allocation failure, or
`/proc/meminfo` shows zero hugepages after a reboot.

**Cause.** A distribution upgrade or a kernel update can overwrite the GRUB
configuration that reserves hugepages.

**Fix.**

1. Check `/etc/default/grub.d/` for a hugepages override file.
2. Restore the hugepage kernel arguments from the installation guide.
3. Run `sudo update-grub` and reboot.

**Verify.** `grep HugePages_Total /proc/meminfo` shows the configured
count.

**Source.** Installation guide hugepages configuration.

## CUDA driver conflicts after a failed install

**Symptom.** `nvidia-smi` fails, or the driver version does not match the
CUDA toolkit after a partial install.

**Cause.** Old driver packages remain and conflict with the new install.

**Fix.** Purge all NVIDIA packages, then install the driver again:

```bash
sudo apt-get purge '*nvidia*' '*cuda*'
sudo apt-get autoremove
```

Then follow the driver install steps in the installation guide.

**Verify.** `nvidia-smi` shows the driver and all GPUs.

**Source.** Installation guide driver installation.



## PTP: send sync failed

**Symptom.** `ptp4l` logs `send sync failed` or
`tx_timestamp_timeout`.

**Cause.** The NIC or its driver does not deliver transmit timestamps.
This often follows a driver or firmware change.

**Fix.**

1. Check hardware timestamping support: `ethtool -T <interface>`.
2. Confirm the interface name and the PTP configuration match.
3. Increase `tx_timestamp_timeout` in the `ptp4l` configuration if the
   hardware is slow to respond.

**Verify.** `ptp4l` reaches the `LISTENING` or `SLAVE` state without sync
errors.

**Source.** Installation guide PTP troubleshooting (tx_timestamp_timeout).

## GDRCopy installed before the CUDA driver

**Symptom.** GDRCopy tests fail, or `gdrcopy_copybw` reports an error.

**Cause.** GDRCopy was installed before the NVIDIA driver. Its kernel
module was built against the wrong headers.

**Fix.** Install GDRCopy again after the CUDA driver. Run the GDRCopy
sanity tests from its package.

**Verify.** The GDRCopy sanity tests pass.

**Source.** Installation guide GDRCopy installation.

## nvidia-container-toolkit missing or too old

**Symptom.** `docker run --gpus all` fails, or the container cannot see
the GPUs.

**Possible cause.** The toolkit is missing or its Docker runtime configuration
is incomplete. Check the host's toolkit version against the installation guide;
a version number alone does not establish the cause of GPU invisibility.
The guide directs versions older than 1.17.4 to upgrade to the current version,
not to install 1.17.4 as a target.

**Fix.** Install or upgrade the toolkit on the **host**, not inside the cuBB
container. Follow the installation guide for the supported package version
and Docker runtime configuration. Restart Docker on the host after the
change; this can interrupt running containers.

**Verify.** `docker run --rm --gpus all ubuntu nvidia-smi` lists the GPUs.

**Source.** Installation guide toolkit installation (upgrade older than 1.17.4 to current version).

## GPUDirect RDMA: nvidia-peermem not loaded

**Symptom.** RDMA tests fail, or the log shows that GPUDirect RDMA is not
available.

**Cause.** The `nvidia-peermem` kernel module is not loaded.

**Fix.**

1. Load the module: `sudo modprobe nvidia-peermem`.
2. Load it at boot. Add it to `/etc/modules-load.d/`.

**Verify.** `lsmod | grep nvidia_peermem` shows the module.

**Source.** Installation guide DPDK/GPU-memory mapping (nvidia-peermem).

## MIG configuration lost after reboot

**Symptom.** MIG instances are missing after a reboot.

**Cause.** MIG configuration is not persistent by default.

**Fix.**

1. Follow the release's “Setting up MIG for Aerial” procedure for the target
   GPU. `sudo nvidia-smi -i <GPU_ID> -mig 1` enables **MIG mode**, not GPU
   persistence. Select the intended GPU; omitting `-i` applies the mode to all
   GPUs.
2. Recreate the required instances using the GPU's supported profiles and
   verify the partitions. The guide notes that the commands may need to be
   repeated after a reboot. Do not substitute GPU persistence mode for MIG
   instance recreation.

**Verify.** `nvidia-smi mig -lgi` lists the instances after a reboot.

**Source.** Release "Setting up MIG for Aerial" procedure.

## MPS daemon not running

**Symptom.** Multi-process GPU jobs fail to start, or MPS clients report
`Connection refused`.

**Cause.** The MPS control daemon is not running.

**Fix.** Start the MPS control daemon with the user and pipe directories
from the release documentation. Start it before the L1 process.

If MPS startup reports that the pipe path is too long, recreate the pipe
directory at a shorter local path and restart MPS. Set
`CUDA_MPS_PIPE_DIRECTORY` to the same path for the daemon and its clients.
Do not remove a pipe directory used by a running MPS instance.

**Verify.** `echo get_server_list | nvidia-cuda-mps-control` lists a
server.

**Source.** Release documentation MPS configuration; [MPS pipe-directory
settings](https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html#cuda-mps-pipe-directory).
Path-length failure reported during SDK review.

## cuBB system checks

**Symptom.** You do not know which prerequisite is missing.

**Fix.** Run the system check script from the SDK. It checks the driver,
Docker, the container toolkit, hugepages, and related settings:

```bash
python3 ./cuPHY/util/cuBB_system_checks/cuBB_system_checks.py
```

**Verify.** Every check reports pass.

**Source.** `cuPHY/util/cuBB_system_checks/cuBB_system_checks.py`.
