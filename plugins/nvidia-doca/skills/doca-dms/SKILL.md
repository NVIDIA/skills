---
license: Apache-2.0
name: doca-dms
description: >
  Operate NVIDIA DOCA Management Service on a BlueField, Arm/x86 host,
  or Kubernetes pod: from DOCA 3.5 the local `dms-cli` (one command per
  YANG path, no server), and the `dmsd` + `dmspe` service: choose deployment and
  authentication, configure `-allowed_users` and `dmsgroup`, use gNMI
  Get/Set, run supported gNOI workflows, and debug
  frontend/backend failures. Trigger even without "DMS" for "manage a
  remote BlueField over gRPC", "gNOI reboot from orchestrator", or
  fleet-management requests. SAFETY: reboot, OS install, factory-reset,
  and managed-file deletion are destructive and require target-bound
  explicit confirmation; never invoke them speculatively. Route
  installation and library/API build questions elsewhere, and route
  telemetry streaming and aggregation to doca-dts (DOCA Telemetry
  Service).
metadata:
  author: NVIDIA <doca-feedback@nvidia.com>
  kind: service
  doca_version: "3.6"
  tags: "doca, dms, gnmi"
compatibility: >
  DOCA service shipped with the DOCA install at /opt/mellanox/doca on
  the management endpoint (x86 host (non-DPU), BlueField Arm, or
  Kubernetes pod) on Linux (Ubuntu 22.04/24.04 or RHEL/SLES); `dmsd` +
  `dmspe` run there, and DMS is also pulled as an NGC container image.
  Verify the public DMS guide version matches the installed DOCA release
  before quoting flags or YANG paths. The validation steps require a
  live DOCA install.
---

# DOCA Management Service (DMS)

> **Host checks.** Commands here that inspect the user's DOCA host (listing or reading `/opt/mellanox/doca`, release files such as `/etc/mlnx-release` or `/etc/nvidia/bf-release`, `/dev/mst`) or reach the BlueField (RShim, SSH, BMC) are for that host. Run them yourself only if the user confirms you are on it; otherwise answer from this skill, give the commands for the user to run, and treat values you can't see as unknown.

> **Boundary: installing DOCA or picking a BFB is not DMS.** A fresh
> host with nothing installed, *which DOCA host packages* or *which BFB
> image so versions line up* involves no device-management operation, so
> no `dmsd` launch or gNMI / gNOI workflow is started and no package names
> are listed from memory. Do not answer with only "out of scope"; give the
> user both routes and the concrete next steps they own:
> 1. **Install → `doca-setup`:** `doca-setup ## configure` prepares the
>    host and installs DOCA from the public install guide,
>    `doca-setup ## test` confirms install health, and
>    `doca-setup ## no-install` is the NGC container path.
> 2. **Host packages vs BFB pairing → `doca-version`:** take the BFB from
>    the same DOCA release as the host packages, then confirm the match
>    with the detection chain (`pkg-config --modversion doca-common`,
>    `cat /opt/mellanox/doca/applications/VERSION`, `doca_caps --version`,
>    and the BFB version on the BlueField) and its four-way match rule.

## When to load this skill

Load this skill for hands-on DOCA Management Service (DMS) operation on a BlueField or ConnectX target with DOCA installed:

- placing `dmsd`
- choosing an auth mode and `-allowed_users`
- driving gNMI Get/Set and gNOI operations
- reading `dmsd`/`dmspe` errors

## Examples

- **"Read or change a BlueField setting locally."** — use `dms-cli`
  (DOCA 3.5+, `/opt/mellanox/doca/services/dms/dms-cli`, no daemon);
  explore the path with `--tree` first.
- **"Manage a fleet remotely over gRPC (gNMI Get/Set, gNOI), with
  mTLS."** — the `dmsd` + `dmspe` service; see *Core answers*.
- **"gNOI reboot from an orchestrator / mlxconfig error."** — destructive
  gate plus backend layer; see *Core answers*.
- **"Deploy DMS and check it came up healthy."** — see the first
  *Core answers* bullet.

## Instructions

**Core answers (answer these directly).** DMS has two surfaces: the local
`dms-cli` (DOCA 3.5+, no server) and, for remote or fleet management over
gRPC, the `dmsd` frontend plus the privileged `dmspe` backend. Remote /
orchestrator questions are answered with `dmsd`, not `dms-cli`.

- **Deploy and verify (quote these commands).** Where it runs: `dmsd` +
  `dmspe` on the BlueField Arm (default) or on the host that owns the
  BlueField PCIe device; the `dmsc` client talks to it locally or remotely
  over the management network; `dms-cli` runs on either side, no server. Image: the NGC
  catalog; never invent a tag. Verify healthy: `dms-cli --tree /nvidia`
  lists the model; for the service, `systemctl status dmsd` and
  `dmsc -a <host>:9339 <auth flags> get --path /state/system/platform`.
  Not up: `journalctl -u dmsd` (or `docker logs` / `kubectl logs` plus
  `/var/log/dms/dms_wrapper.log`) for the frontend, `journalctl -u dmspe`
  for the backend.
- **Remote fleet bring-up with mutual TLS.** Confirm DOCA is installed
  and green via `doca-setup ## test`; run `dmsd` on the BlueField Arm (the
  documented default shape). Pick **mTLS**, one of DMS's four documented
  auth modes (local testing, PAM, credentials, mTLS), after reading the
  guide's *Security Best Practices* subsection; list the gRPC callers in
  `-allowed_users` (applies to all auth modes; `dmsgroup` is only the
  `dmspe` backend gate). Launch `dmsd` with flags quoted from the live
  DMS guide or `dmsd --help`, never invented, under SystemD for
  production. **DMS does not support gNMI `Subscribe`**, so streaming port
  counters goes to the DOCA Telemetry Service (`doca-dts/SKILL.md`), not
  this daemon. Validate: a documented gNMI `Get` against a supported path
  returns the expected shape; a request without a client certificate is
  rejected; persistency is probed only on an isolated, reversible path;
  save a capability snapshot. Details: `TASKS.md ## configure`,
  `## run`, `## test`.
- **gNOI `Reboot` from an orchestrator.** Reboot, OS install,
  factory-reset and managed-file deletion are destructive: verify the
  target device identity and obtain authorization bound to that target
  and action (an explicit user reply, or an approved-system authorization
  artifact in unattended runs); otherwise stop with
  `confirmation_required`. Never issue them speculatively or as a side
  effect of another task.
- **An error mentioning `mlxconfig`.** That is the **backend /
  underlying-tool layer** of [CAPABILITIES.md ## Error taxonomy](CAPABILITIES.md#error-taxonomy):
  the request reached `dmspe` and the tool failed. Preserve the raw gRPC
  status code and message verbatim (after redacting secrets), read the
  frontend `journalctl -u dmsd` and then the backend `journalctl -u dmspe`,
  and treat `mlxconfig`'s own documentation as authoritative; DMS is only
  the conduit. Error layers in order: transport / gRPC → authentication /
  authorization → path / operation → backend / underlying tool → DOCA
  library.

**Local `dms-cli` (DOCA 3.5+).** `dms-cli -t pci/<BDF> /nvidia/mode/operating-mode`
reads a value; the same path plus a value sets it; explore with
`--tree /nvidia`, `--describe <path>`, `list-xpaths <path>`; script with
`--json`; validate with `--dry-run`; VFs / SFs take
`-t pci/<BDF>,pf<N>vf<M>` or `pf<N>sf<M>`. It may need `sudo` or
`dmsgroup` membership. Firmware or BFB installs
(`/nvidia/provisioning/install`), resets and mode changes are
hardware-state changes: follow `doca-hardware-safety`.

**How to use this skill.** Open [TASKS.md](TASKS.md) for configure / run
/ `dms-cli` / gNMI / test / debug procedures and
[CAPABILITIES.md](CAPABILITIES.md) for auth modes, deployment shapes and
gNMI / gNOI scope. Answer from them, quoting only their symbols and
commands. Open guide pages only through `doca-public-knowledge-map`
(opening the DMS guide URL from it is expected when a step says to quote
the live guide); no free web browsing. Give environment checks as
commands for the user's host. For out-of-scope requests, name the owning
skill and stop.

## Audience

Operators and platform teams who deploy and operate DMS to manage
BlueField or ConnectX targets from a central control plane: running
`dmsd`, integrating gNMI / gNOI clients, choosing an auth mode, or wiring
DMS into Kubernetes. DMS is a service, not a library; nothing links
against it. Check the DMS guide's release status for your version.

## What this skill deliberately does not ship

No pre-baked DMS configs or `dmsd` flag bundles, no gNMI / gNOI client
programs, no TLS material, credentials or PAM stanzas, and no
`samples/`, `templates/` or `reference/` subtree.

## Loading order

1. Confirm the question is a DMS operation (see the boundary above).
2. Architecture, deployment shapes, auth modes, protocol / path inventory,
   persistency, logging and security posture:
   [CAPABILITIES.md](CAPABILITIES.md).
3. Configure / build / modify / run / test / debug: [TASKS.md](TASKS.md).
4. Apply the destructive-operation gate in every phase, including test
   and debug; no earlier confirmation carries forward.

## Related skills

- `doca-public-knowledge-map/SKILL.md` — the public DMS guide.
- `doca-setup/SKILL.md` — install and env preparation on the management
  endpoint; `doca-version/SKILL.md` — host-package vs BFB pairing.
- `doca-dts/SKILL.md` — streaming telemetry (DMS has no `Subscribe`).
- `doca-hardware-safety/SKILL.md`, `doca-programming-guide/SKILL.md`.
