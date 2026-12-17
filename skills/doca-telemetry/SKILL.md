---
license: Apache-2.0
name: doca-telemetry
description: >
  Use this skill to read DOCA hardware-counter events from a `doca_dev`
  through the per-domain Telemetry reader libraries:
  `doca_telemetry_pcc`, `_dpa`, `_diag`, `_adp_retx`, `_phy`, and
  `_pci`. It covers capability checks, context creation, startup, and
  per-domain reads or samples. Trigger for implicit requests such as
  "read PCC counters from my BlueField app", "sample DPA counter
  exports", or "expose PHY, PCI, or DIAG counters from this doca_dev".
  This is the counter-reader surface, not a NetFlow, IPFIX, or
  local-socket collector. Route publishing and export to
  `doca-telemetry-exporter`; route the deployed DOCA Telemetry Service
  to `doca-dts`, and collectors and plain stdout logging elsewhere.
metadata:
  author: NVIDIA <doca-feedback@nvidia.com>
  kind: library
  doca_version: "3.6"
  tags: "doca, telemetry, counters"
compatibility: >
  Requires DOCA SDK (a local install at /opt/mellanox/doca, the NGC DOCA
  container, or a remote DOCA host) on Linux (Ubuntu 22.04/24.04 or
  RHEL/SLES) with a BlueField DPU or ConnectX NIC attached. On the user's
  DOCA host, reads the user's local install via `pkg-config
  doca-telemetry` and inspects
  /opt/mellanox/doca/{lib,include,samples,applications}. The validation
  steps require a live DOCA install.
---

# DOCA Telemetry

> **Host checks.** Commands here that inspect the user's DOCA host (listing or reading `/opt/mellanox/doca`, release files such as `/etc/mlnx-release` or `/etc/nvidia/bf-release`, `/dev/mst`) or reach the BlueField (RShim, SSH, BMC) are for that host. Run them yourself only if the user confirms you are on it; otherwise answer from this skill, give the commands for the user to run, and treat values you can't see as unknown.

> **Boundary: publishing your own metrics is not this skill.** A request
> to define an event schema, emit application metrics or push events to a
> collector belongs to `doca-telemetry-exporter`. Say that
> `doca-telemetry` (the hardware-counter reader) does not cover it, hand
> the whole request to `doca-telemetry-exporter/SKILL.md` by name and
> stop; do not walk this skill's workflow or the exporter's steps
> (schema, types, source, report, flush) here, not even as a summary.

## When to load this skill

Load this skill for hands-on DOCA Telemetry hardware-counter reading:

- picking the per-domain header: PCC, DPA, DIAG, ADP retransmit, PHY or PCI
- checking the domain with its `_cap_is_supported` call first
- walking the create → configure → start → query → stop lifecycle
- reading `DOCA_ERROR_*` returns from those calls

Publishing application telemetry belongs to `doca-telemetry-exporter`.

## Examples

- **"I need to define my own event schema and publish my application's
  metrics to a collector."** — out of scope for `doca-telemetry`; owned
  by `doca-telemetry-exporter`. Name it and stop.
- **"Build a collector (or a second program) that receives my exporter's
  events."** Do not write a collector, not even as an example. Say first
  that no DOCA library or `doca_telemetry_*` function consumes, subscribes
  to or collects exporter events, and that `doca-telemetry` only reads a
  device's hardware counters. The documented receiver is the DOCA Telemetry
  Service (`doca-dts`) over IPC, or the exporter's file output. Hand the
  publishing side to `doca-telemetry-exporter/SKILL.md` by name and stop.

- **"Read PCC counters from my BlueField app."** — this is in
  scope. Use the per-domain Telemetry reader; do not stand up
  DTS or an exporter here. Sequence: `doca_telemetry_pcc_cap_is_supported`
  on the device, create the PCC context on the open `doca_dev`
  (`doca_telemetry_pcc_rep_create` for a representor), start it, read
  once with `doca_telemetry_pcc_get_counters`, then stop and destroy.
  Reads before start return `DOCA_ERROR_BAD_STATE`.
- **"Sample DPA counter exports."** — stay on
  `doca_telemetry_dpa` reads. Publishing those samples belongs
  to the exporter skill.

## Instructions

**Core answers (answer these directly, no prerequisite gate).**

- **Lifecycle per domain:** `doca_telemetry_<domain>_cap_is_supported(devinfo)`
  → `doca_telemetry_<domain>_create(dev, &ctx)` → domain setters →
  `_start` → read → `_stop` → `_destroy`. This is a per-domain
  create/start surface, not the generic `doca_ctx_*` lifecycle. A read
  before start returns `DOCA_ERROR_BAD_STATE`.
- **DIAG counters:** `doca_telemetry_diag_cap_is_supported(devinfo)` →
  `doca_telemetry_diag_create` → `_set_sample_mode` / `_set_sample_period`
  / `_set_log_max_num_samples` → `doca_telemetry_diag_apply_config` →
  `doca_telemetry_diag_apply_counters_list_by_id` → `_start` →
  `doca_telemetry_diag_query_counters`. Querying before `_apply_config`
  + `_start` returns `DOCA_ERROR_BAD_STATE`. Out-of-range sample settings
  return `DOCA_ERROR_INVALID_VALUE` against caps such as
  `doca_telemetry_diag_cap_get_log_max_num_samples`.
- **`DOCA_ERROR_AGAIN` on a read / query** means the snapshot or sample
  cycle is not ready yet. Looping on it as fast as possible (a tight
  spin) is wrong: retry only after the sample window (for diag, after the
  previous sampling cycle completes), with no config change between
  retries; after two unchanged windowed retries, escalate to
  `TASKS.md ## debug`.
- **PCI has no `doca_telemetry_pci_cap_is_supported`.** Gate each PCI
  feature with its own cap, then call that feature's read. An answer
  about PCI support names both halves of each pair (cap → read):
  - `doca_telemetry_pci_cap_management_info_is_supported` →
    `doca_telemetry_pci_read_management_info`
  - `doca_telemetry_pci_cap_perf_counters_1_is_supported` →
    `doca_telemetry_pci_read_perf_counters_1`
  - `doca_telemetry_pci_cap_latency_histogram_is_supported` →
    `doca_telemetry_pci_read_latency_histogram`

  PHY differs: `doca_telemetry_phy_cap_is_supported(devinfo)` plus
  per-sub-area PHY caps.
- **`DOCA_ERROR_NOT_SUPPORTED` from a cap query** is the final answer for
  this device + install (the domain or feature is not exposed), not a bug
  to retry.

**Answer contract (reading device telemetry).** There is no DOCA
"collector context". This skill's path is direct counter reading: create,
start, read, stop, destroy; calls before start return
`DOCA_ERROR_BAD_STATE`. When the user's design also involves the exporter,
name it as the publishing side (schema and types, source, start, report,
flush) without walking it. Staging: the IPC path needs DTS running
(`doca_telemetry_exporter_check_ipc_status`), the file-output smoke does not.
Check the install's limits and per-domain `doca_telemetry_*_cap_*` queries
before assuming any.

**Non-negotiable when the user wants to RECEIVE / consume / collect
exporter events:** there is no DOCA library a second program links to
consume them, and no consume, subscribe or collector function exists in
any `doca_telemetry_*` header. Never write one, not even as an example.
Say so first, then answer with the documented model: the app links
`doca-telemetry-exporter` to publish; the receiver is DTS (`doca-dts`)
over IPC, or a reader of the exporter's file output; the publisher
lifecycle belongs to `doca-telemetry-exporter/SKILL.md`, so hand it
there and stop.

Follow Loading order below. Open the tasks companion for configure /
read / debug. Open the capabilities companion for the per-domain
readers. Open only the companion the question needs; open both when
the question spans both (for example a configure step that depends
on a per-domain cap or clear-on-read decision) — that is expected,
not a violation.

**Where to start:** This skill assumes DOCA is already installed
and the user is doing **hands-on hardware-counter-reader work** —
opening a per-domain `doca_telemetry_<domain>` context against a
`doca_dev` and reading the latest hardware-counter snapshot for
that domain. The library is the **counter-READER** half of DOCA
telemetry; it is NOT a NetFlow / IPFIX collector and NOT a
generic schema-event consumer (there is no NetFlow / IPFIX /
local-socket transport surface in the public header).
Open the tasks companion if the user wants to *do* something
(configure / build / modify / run / test / debug); open
the capabilities companion when the question is *which
hardware-counter domains can this device read* on this install
(PCC, DPA, DIAG, ADP_RETX, PHY, PCI). If the user has not
installed DOCA yet, route to
`doca-setup/SKILL.md` first. If the user is
confused about whether they want this library (HW-counter
reader on a `doca_dev`) or
`doca-telemetry-exporter/SKILL.md`
(the publisher / export side, which is a separate library and
publishes structured telemetry / labeled metrics / OTLP logs),
read the reader-vs-exporter role split in
the capabilities companion
BEFORE configuring anything; mixing the two is the load-bearing
first-app failure for this skill. If the user is asking about
**DOCA Telemetry Service (DTS) as deployed**, route to `doca-dts`.

## Audience and scope

External developers whose C/C++ code (or an FFI wrapper of the same C
ABI, `pkg-config` module `doca-telemetry`) calls
`doca_telemetry_<domain>_*` to read hardware counters off a `doca_dev`.
Not for contributors to DOCA Telemetry itself, not for the publishing /
export side (`doca-telemetry-exporter/SKILL.md`), not for the deployed
DOCA Telemetry Service (`doca-dts`), not for installing DOCA
(`doca-setup/SKILL.md`). Plain stdout logging is `doca-log`.

## Loading order

1. Confirm the user wants to READ per-domain hardware counters (not
   publish them, not deploy DTS, not build a NetFlow / IPFIX collector).
2. Answer from the *Core answers* above when they cover the question.
3. For role split, domains, lifecycle, cap queries, the error taxonomy,
   observability and safety, see [CAPABILITIES.md](CAPABILITIES.md).
4. For configure / build / modify / run / test / debug workflows, see
   [TASKS.md](TASKS.md).

## Related skills

- `doca-telemetry-exporter/SKILL.md` — the publishing / export side; a
  separate library, not a collector pair with this one.
- `doca-public-knowledge-map/SKILL.md` — public guide
  `https://docs.nvidia.com/doca/sdk/DOCA-Telemetry/index.html`; samples
  under `/opt/mellanox/doca/samples/doca_telemetry/`.
- `doca-setup/SKILL.md`, `doca-version/SKILL.md`,
  `doca-programming-guide/SKILL.md` (pkg-config + meson build),
  `doca-debug/SKILL.md` (cross-cutting debug ladder),
  `doca-structured-tools-contract/SKILL.md`, `doca-dts`, `doca-log`.
