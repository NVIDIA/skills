---
license: Apache-2.0
name: doca-urom-svc
description: >
  Operate the DOCA UROM Service container on BlueField Arm for remote
  memory operations (puts, gets, atomics, collectives) enqueued by a
  paired host using `doca-urom`: pull the NGC image, choose the UCX
  component, size queues, configure Comch pairing, and align host and
  service versions. SECURITY: the service has no standalone access
  control; Comch pairing and RDMA permissions are the boundary. Pair
  only intended hosts, expose least-privilege memory regions, and verify
  both views before start. Trigger for slow UCX collectives, unexpected
  NOT_PERMITTED, or missing completions. Do not use for host application
  code, MPI/UCX integration design, or DOCA install.
metadata:
  author: NVIDIA <doca-feedback@nvidia.com>
  kind: service
  doca_version: "3.6"
  tags: "doca, urom, service"
compatibility: >
  BlueField-Arm-only DOCA service container; pulled from NVIDIA NGC and
  started under the BlueField OS container runtime. Host-side install is
  irrelevant — the host's relationship to this service is via the paired
  `doca-urom` library over a `doca-rdma` substrate. The validation steps
  require a live DOCA install.
---

# DOCA UROM Service

> **Host checks.** Commands here that inspect the user's DOCA host (listing or reading `/opt/mellanox/doca`, release files such as `/etc/mlnx-release` or `/etc/nvidia/bf-release`, `/dev/mst`) or reach the BlueField (RShim, SSH, BMC) are for that host. Run them yourself only if the user confirms you are on it; otherwise answer from this skill, give the commands for the user to run, and treat values you can't see as unknown.

**Scope first.** This skill operates the DPU-side service container.
Writing the host-side application code that creates the UROM context,
queries the plugins list and submits offloaded operations (from an MPI or
UCX job, for example) is not this skill: route it to the host library
skill `doca-urom/SKILL.md` — `doca-urom ## configure` for host-side
bring-up, `doca-urom ## build` for the build pattern, `doca-urom ## test`
for the host smoke — and do not walk BlueField service container
deployment as the answer. The host library and this service are a paired
contract; MPI / UCX collective design belongs to upstream MPI / UCX
documentation.

## When to load this skill

Load this skill for hands-on DOCA UROM Service deployment on a BlueField with DOCA installed:

- deciding whether UROM is the right offload
- deploying and configuring the service container
- debugging service-side failures

Host-side UROM programming belongs to `doca-urom`.

## Examples

- **"Slow UCX collectives on a BlueField pair."** — in scope for the
  DPU-side service container; host app code belongs to `doca-urom`.
- **"DOCA_ERROR_AGAIN forever after N enqueues — raise the queue
  depth?"** — not first; see *Core answers*.
- **"NOT_PERMITTED — where is the daemon's authorization list?"** — there
  is none; see *Core answers*.

## Instructions

**Core answers (answer these directly).** Walk the layers of
[CAPABILITIES.md ## Error taxonomy](CAPABILITIES.md#error-taxonomy) in
order (container runtime → service-side resource → RDMA substrate →
paired-version) and never recommend a service config change before naming
the layer.

- **Enqueues succeed, then every enqueue returns `DOCA_ERROR_AGAIN`
  forever and no completions come back — raise the queue depth?** Not
  first. Walk these steps:
  1. Clear the container runtime layer (container running, not
     restart-looping).
  2. Treat it as the **service-side resource layer**: read the service
     container logs for queue-saturation or handler-stuck lines before
     changing anything.
  3. Check the RDMA substrate: `ibv_devinfo` on the BlueField port the
     service uses must show `PORT_ACTIVE`, with no substrate error
     counters or `DOCA_ERROR_IO_FAILED`. Completions that never fire on an
     unhealthy substrate go to `doca-rdma TASKS.md ## debug`, not to
     service config.
  4. Raise the enqueue queue depth only if it is sized below the host's
     in-flight depth, and never silently: a constantly saturating queue
     can hide an RDMA substrate problem. Any daemon flag change goes
     through the container's `SERVICE_ARGS`, with flags quoted from the
     public DOCA UROM Service Guide or the daemon's `--help`, never
     invented.
- **Host sees `DOCA_ERROR_NOT_PERMITTED`; where is the authorization
  list?** There is no service-side authorization list: the shipped service
  has no standalone access control. Access is governed by DOCA Comch
  endpoint pairing plus the underlying RDMA permissions, so
  `DOCA_ERROR_NOT_PERMITTED` is a Comch / RDMA / `doca_dev` signal.
  Verify the Comch mapping contains only the intended host endpoint(s)
  with the read-only `doca-comm-channel-admin/SKILL.md` scan and
  `doca-comch TASKS.md ## test`, and check via `doca-rdma TASKS.md ## test`
  that exported memory regions and permissions are narrow and sufficient.
  Reject wildcard or broad pairing and over-broad memory exports as fixes.

**Where to start:** To deploy or run the service container, open
[TASKS.md](TASKS.md) at `## configure`; for what the service executes and
how it pairs with the host library, open
[CAPABILITIES.md](CAPABILITIES.md). If DOCA is not installed on the
BlueField yet, route to `doca-setup/SKILL.md` first.

**How to use this skill.** Read this file, then the companion `## <name>`
section the question needs, and answer from it, quoting only its symbols
and commands. When a step says to quote from the live guide, take that
guide's URL from `doca-public-knowledge-map` and read only that page. For
out-of-scope requests, name the skill that owns them and stop.

## Audience

Operators and platform teams who deploy the DOCA UROM Service container on
BlueField Arm to execute the remote memory operations that HPC / UCX / MPI
host workloads enqueue through `doca-urom`: choosing exposed UCX
components and collectives, sizing the enqueue queue depth, wiring the
Comch endpoint pairing, and validating the host-library + DPU-service pair
end-to-end. It is a service (a container to configure), not a library;
there is nothing to link. Deploy it only when the workload benefits from
offload; offload is not free.

## What this skill deliberately does not ship

No pre-baked flag / env bundles or `SERVICE_ARGS` strings, no container
image names, tags or registry paths (take them from the public guide via
`doca-public-knowledge-map ## DOCA services` (`doca-public-knowledge-map/SKILL.md#doca-services`),
paired with the host library version), no host-side `doca-urom` source or
MPI / UCX glue, and no `samples/`, `templates/` or `reference/` subtree.

## Loading order

1. Confirm the question is about the DPU-side service (not host code,
   which is `doca-urom`).
2. For deployment shape, the paired-contract model, configuration axes,
   pairing surface, error taxonomy, observability, version coupling and
   safety policy, see [CAPABILITIES.md](CAPABILITIES.md).
3. For configure / build / modify / run / test / debug, see
   [TASKS.md](TASKS.md).

## Related skills

- `doca-urom/SKILL.md` — the paired host-side library (enqueues; this
  service executes).
- `doca-rdma/SKILL.md` — the RDMA substrate the service moves bytes over;
  substrate faults (`DOCA_ERROR_IO_FAILED`) are fixed there.
- `doca-comch/SKILL.md`, `doca-comm-channel-admin/SKILL.md` — the Comch
  pairing that governs access.
- `doca-public-knowledge-map/SKILL.md`, `doca-setup/SKILL.md`,
  `doca-version/SKILL.md`, `doca-structured-tools-contract/SKILL.md`.
