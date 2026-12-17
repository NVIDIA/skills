# DOCA Device Emulation capabilities, version overlay, errors, observability, safety

**Where to start:** Pick the H2 anchor that matches your
question (umbrella architecture / sub-library selection /
per-sub-library Core context / capability discovery / version
/ errors / safety) and read that section end-to-end. The
tables in each section are the load-bearing content; the prose
around them is interpretation.

Read this file when the loader sent you here from
[SKILL.md](SKILL.md). For the *how* of executing each pattern
(the verbs `configure / build / modify / run / test / debug`),
jump to [TASKS.md](TASKS.md). For the canonical DOCA
version-handling rules that this skill layers a Device
Emulation overlay on top of, see
`doca-version/SKILL.md`. For the
host-side kernel driver layer that consumes the emulated PCIe
device, route via
`doca-public-knowledge-map/SKILL.md`
to the upstream Linux kernel virtio / PCIe documentation — the
host kernel driver layer is *not* part of DOCA and is not
re-explained here.

## Pattern overview

Every Device Emulation question this skill teaches resolves
into one of SEVEN patterns. The patterns are CLASSES — they apply
across every Device Emulation release and every BlueField
generation + firmware combination, not just the worked examples
shown.

| Pattern | When it applies (class shape) | Where the substance lives |
| --- | --- | --- |
| 1. Pick the right sub-library FIRST | Decide which Device Emulation sub-library matches the emulated PCIe class the user is building. This skill covers the five sub-libraries in the selection table below (PCI Generic, virtio-net, virtio-fs, virtio-blk, NVMe) end-to-end. For any other installed Device Emulation surface, enumerate the exact `pkg-config` modules and public headers on that install and route to its verified public guide or packaged service; do not synthesize a shorthand module, symbol family, or source-tree path. | [`## Capabilities and modes`](#capabilities-and-modes) sub-library selection table + [TASKS.md ## configure](TASKS.md#configure) step 1 |
| 2. Confirm the umbrella architecture is the right shape | The host must be able to load a kernel driver for the emulated device class; the DPU must be able to run the backend as a user-space DOCA program — Device Emulation is *not* the answer when standard NIC behavior is enough or when the user wants a packaged service | [`## Capabilities and modes`](#capabilities-and-modes) umbrella architecture + path-selection rules |
| 3. Stand up the per-sub-library Core context | DOCA Core lifecycle for the chosen sub-library: one context per emulated device per sub-library; configure → start → host driver attaches → use → stop → destroy | [`## Capabilities and modes`](#capabilities-and-modes) per-sub-library context shape + [TASKS.md ## configure](TASKS.md#configure) step 4 |
| 4. Discover per-sub-library capabilities | Query the matching `doca_devemu_<sub>_cap_*` family against the active `doca_devinfo` BEFORE assuming a feature bit or device characteristic is available; sub-libraries do not share capability surfaces | [`## Capabilities and modes`](#capabilities-and-modes) capability-query rule + [TASKS.md ## configure](TASKS.md#configure) step 3 |
| 5. Honor dual-axis env preconditions | DPU-side privileges to perform PCIe-level emulation (typically sudo) AND BlueField firmware-level enablement of the specific emulation type the user wants; both must be true before any `doca_devemu_*` create call | [`## Safety policy`](#safety-policy) env-precondition matrix + [TASKS.md ## configure](TASKS.md#configure) step 2 |
| 6. Diagnose a Device Emulation error | Map `DOCA_ERROR_NOT_SUPPORTED` / `_NOT_PERMITTED` / `_BAD_STATE` / `_INVALID_VALUE` / `_IO_FAILED` to a root cause without leaving the Device Emulation layer prematurely | [`## Error taxonomy`](#error-taxonomy) + [TASKS.md ## debug](TASKS.md#debug) |

Two cross-cutting rules that apply to *every* pattern above:

- **Sub-library selection precedes everything.** *"Use DOCA
  Device Emulation"* is not actionable on its own — the API
  surface, the `pkg-config` module, the capability-query
  family, the sample tree under
  `/opt/mellanox/doca/samples/doca_devemu/`, and
  the firmware-level enablement axis ALL depend on whether
  the user is building a PCI Generic device, a virtio-net
  device, a virtio-fs device, a virtio-blk device, or an NVMe
  controller. An agent that begins writing
  code (or quoting symbols) before pinning the sub-library is
  wrong for every Device Emulation release.
- **The library is the building block; the packaged services
  are different artifacts.** DOCA SNAP Service and DOCA
  Virtio-net Service are packaged daemons built *on top of*
  this library. The library is the right answer when the user
  is writing a custom backend; the service is the right
  answer when the user wants a packaged solution and is
  willing to let the service own the backend implementation.
  Conflating the two is the single most common Device
  Emulation first-app design error and the cleanest place to
  fail fast.

## Capabilities and modes

DOCA Device Emulation is an **umbrella library**: a shared
architecture across the five sub-libraries covered end-to-end here,
each of which exposes its
own API surface, `pkg-config` module, sample tree subdirectory,
and capability-query family. The umbrella architecture is
constant; the per-sub-library specifics differ.

**Umbrella architecture — what every Device Emulation
deployment looks like.**

| Side | What runs there | What the user provides | What DOCA provides |
| --- | --- | --- | --- |
| Host | The host operating system, the host's standard PCIe enumeration, and the host kernel driver matching the emulated device class (e.g. the upstream `virtio_net` kernel driver for a virtio-net emulation, the upstream `virtio_fs` kernel driver for a virtio-fs emulation, for PCI Generic, the user-supplied host driver or access mechanism) | Nothing DOCA-specific — the host sees a *real-looking* PCIe device and binds the standard kernel driver to it | The PCIe surface the host's kernel driver sees |
| DPU (BlueField Arm) | User-space DPU code that links against the chosen Device Emulation sub-library, runs the backend logic for the emulated device, and uses the doorbell / DMA primitives the sub-library exposes to react to host driver activity | The backend implementation (e.g. packet forwarding for a virtio-net device, the storage backend for a SNAP-style device, the filesystem implementation for a virtio-fs device) | The `doca_devemu_<sub>_*` C API surface, the DOCA Core context for the sub-library, the doorbell / DMA primitives, and the per-sub-library capability-query family |

The agent's rule: when the user asks *"what backend should I
write"*, that is a domain question (storage / networking /
filesystem design), NOT an API question — route via
`doca-public-knowledge-map/SKILL.md`
to the public DOCA Device Emulation umbrella guide and the
per-sub-library guides linked from it, plus the user's own
domain expertise. When the user asks *"how do I expose an
emulated PCIe device from the DPU and react to host driver
calls"*, that is this skill's scope.

**Sub-library selection — the load-bearing first move.**
Before any code is written, the agent must pin the sub-library
the user needs. Different sub-libraries have different APIs,
different `pkg-config` modules (per the per-sub-library guides
reachable via
`doca-public-knowledge-map/SKILL.md`),
and different firmware-level enablement axes.

| User intent | Sub-library | Why this sub-library is the answer |
| --- | --- | --- |
| Build a custom emulated PCIe device whose interface does not match any standard virtio class (e.g. a custom PCIe peripheral for prototyping, a security-isolated device with a custom PCIe surface, a research device with bespoke registers) | PCI Generic — raw PCIe device emulation | Gives the user direct control over the PCIe surface the host sees; the host enumerates it as a generic PCIe device; operating its custom contract needs a host driver or access mechanism the user supplies. The user owns the entire register / interrupt / BAR / configuration-space contract |
| Expose a virtio network device to the host backed by custom DPU-side packet processing (e.g. a custom packet-forwarding logic the user wants the host to see as a standard virtio NIC) | virtio-net — emulated virtio network device | The host sees a standard virtio-net device and binds its upstream `virtio_net` kernel driver; the user only writes the DPU-side backend. The virtio framing + feature-negotiation is handled by the sub-library |
| Expose a virtio filesystem to the host backed by custom DPU-side filesystem logic (e.g. a network-attached or specialized filesystem the host should see as a standard virtio-fs device) | virtio-fs — emulated virtio filesystem device | The host sees a standard virtio-fs device and binds its upstream `virtio_fs` kernel driver; the user only writes the DPU-side backend. The virtio-fs request shape is handled by the sub-library |
| Expose a virtio-blk storage device to the host backed by custom DPU-side storage logic (e.g. a custom virtio-blk device whose blocks are served by DPU-side code) | virtio-blk — emulated virtio block device | The host sees a standard virtio-blk device; the user only writes the DPU-side backend. The virtio-blk sub-library exposes the queue counter, DMA device attachment, and capability-query families declared in the devemu public header |
| Expose an NVMe storage device to the host backed by custom DPU-side storage logic (e.g. a custom NVMe controller whose namespaces are served by DPU-side code) | NVMe — emulated NVMe controller | The host sees a standard NVMe controller and binds its upstream `nvme` kernel driver; the user writes the DPU-side backend. The NVMe sub-library exposes the controller/queue/doorbell surface, including the DOCA 3.6 public CQ, PCI controller info, event, enable/disable, and DMA device attachment APIs |
| Want a packaged NVMe / virtio-blk storage backend without writing the backend code yourself | None of this skill — DOCA SNAP Service; route via `doca-public-knowledge-map/SKILL.md` | SNAP is a packaged storage service built on top of Device Emulation; the user does not implement the backend. This skill is the *building block* the service uses; the service is a *separate artifact* |
| Want a packaged virtio-net daemon without writing the backend code yourself | None of this skill — DOCA Virtio-net Service; route via `doca-public-knowledge-map/SKILL.md` | Virtio-net Service is a packaged virtio-net daemon built on top of this library's virtio-net sub-library; the user does not implement the backend. The library is the building block; the service is the packaged solution |
| Want standard NIC behavior on the BlueField (no new emulated device class; just shape the data plane on the existing NIC) | None of this skill — use `doca-flow/SKILL.md` + `doca-eth/SKILL.md` | Device Emulation is for *new* emulated PCIe devices the host did not previously see. The BlueField's built-in NIC personality is shaped by Flow + Eth, not by this library |

If the user does not yet know which sub-library they need,
the agent's job is to walk the rows above with the user
before writing any code. Picking a sub-library *for* the user
when the rows do not pin one is a wrong answer regardless of
how clean the rest of the setup goes.

**NVMe sub-library — DOCA 3.6 public API surface.** DOCA 3.6 adds public APIs to the NVMe sub-library. The creation flow is attr-based. For a completion queue, create a `doca_devemu_nvme_cq_create_attr` object, set the queue parameters (qid, qsize, PRP1, physically contiguous, interrupt enable/vector), then create the CQ from either a `doca_devemu_nvme_dev` or a `doca_devemu_nvme_offload_engine`; bind the CQ to an IO, modify/query its doorbell value, and unbind it. For a submission queue, the SQ family covers create/bind/flush/doorbell management. For started-from-export creation, create a `doca_devemu_nvme_dev_create_started_attr` object, set the shared-memory directory path and the event handlers, then call the started-from-export creation entry point with the PCI type, device representor, progress engine, export descriptor, attr, user data, and state-change callback. The public header for the NVMe sub-library declares the `doca_devemu_nvme_*` families: device and IO create, CQ create/bind/modify/query/destroy, SQ create/bind/flush/doorbell management/destroy, device export/shm/state, PCI controller info enumeration, started-from-export creation, device enable/disable, event registration, DMA device attachment, and the `doca_devemu_nvme_cap_*` capability queries (including max PF/VF MSI-X, max export descriptor length, max shared-memory directory path length, and PCI controller management support). Do not treat these as unsupported; they are the DOCA 3.6 public surface for the NVMe sub-library.

**PCI sub-library — DOCA 3.6 public API surface.** The PCI sub-library's public header now declares the `doca_devemu_pci_dpu_db_completion_*` family for DPU doorbell completion, the `doca_devemu_pci_tlp_cap_pcie_is_*_supported` family for PCIe TLP capability queries (part of the broader `doca_devemu_pci_tlp_cap_*` family), and the PCI controller number handling families. These are capability families, not individual functions; query them through the same per-sub-library capability pattern. Do not treat these as unsupported; they are the DOCA 3.6 public surface for the PCI sub-library.

**virtio-net sub-library — DOCA 3.6 public API surface.** DOCA 3.6 adds public APIs to the virtio-net sub-library. The devemu public header declares the `doca_devemu_virtio_dev_*` family for virtio device lifecycle and state control, the `doca_devemu_virtio_dev_get_shm_dir_path` / `doca_devemu_virtio_dev_set_shm_dir_path` family for virtio shared-memory directory configuration, the `doca_devemu_virtio_queue_counters_get_*` family for virtio queue counter getters, and the `doca_devemu_vnet_offload_engine_get_*` family for vnet offload engine ifindex/rep getters. Do not treat these as unsupported; they are the DOCA 3.6 public surface for the virtio-net sub-library.

**virtio-blk sub-library — DOCA 3.6 public API surface.** DOCA 3.6 adds public APIs to the virtio-blk sub-library. The devemu public header declares the `doca_devemu_vblk_*_dma_dev` family for DMA device attachment/removal, the `doca_devemu_vblk_cap_is_*_queue_counter_supported` family for queue counter capability queries, and the `doca_devemu_vblk_offload_engine_create_queue_counters_list` / `doca_devemu_vblk_queue_counters_*` families for queue counter list creation, population, and query. Do not treat these as unsupported; they are the DOCA 3.6 public surface for the virtio-blk sub-library.

**virtio-fs sub-library — DOCA 3.6 public API surface.** DOCA 3.6 adds public APIs to the virtio-fs sub-library. The devemu public header declares the `doca_devemu_vfs_add_dma_dev` family for DMA device attachment, the `doca_devemu_vfs_rm_dma_dev` family for DMA device removal, the `doca_devemu_vfs_cap_get_*` / `doca_devemu_vfs_cap_is_pci_controller_mgmt_supported` families for default-VF-type MSI-X, export-descriptor-length, and PCI-controller-management capability queries, the `doca_devemu_vfs_create_pci_controller_info_list` family for PCI controller info enumeration, the `doca_devemu_vfs_dev_create_started_attr_*` family for started-from-export creation attributes, the `doca_devemu_vfs_dev_*` family for device export/import, and the `doca_devemu_vfs_io_event_vfs_fuse_*` family now including the 64-bit FUSE copy_file_range handler registration entry point. The 64-bit FUSE handler supplements the existing 32-bit handler; both are declared in the devemu public header. Do not treat these as unsupported; they are the DOCA 3.6 public surface for the virtio-fs sub-library.

**The per-sub-library DOCA Core context — one per emulated
device per sub-library.**

| Object class | Per | Lifetime | What it owns | Key calls |
| --- | --- | --- | --- | --- |
| The chosen sub-library's emulated-device context (one of: PCI Generic emulated-device context, virtio-net emulated-device context, virtio-fs emulated-device context, virtio-blk emulated-device context, NVMe emulated-device context) | One per emulated device the DPU is exposing in that sub-library | Created against a `doca_dev` that maps to a BlueField with the matching emulation type enabled in firmware; lives until the host driver is detached and the context is destroyed | The DOCA-side bookkeeping for that emulated device, the registration of the doorbell / DMA primitives the host driver will interact with, and the host-side observability for the emulated device's state | DOCA Core create / configure / start / stop / destroy on the per-sub-library context object; the per-sub-library `doca_devemu_<sub>_cap_*` family for capability queries; the per-sub-library doorbell / DMA primitives for host ↔ DPU interaction |


A DPU exposing more than one emulated device — or emulated
devices in more than one sub-library — needs one per-sub-library
context per emulated device. There is no *"global Device
Emulation context"* that spans sub-libraries; the sub-library
contexts are independent and follow their own lifecycles.

**Doorbell / DMA primitives — the bridge between host driver
and DPU backend.** Each sub-library exposes its own doorbell
and DMA primitives that the host's kernel driver and the
DPU-side backend use to coordinate without each side having to
poll the other unconditionally. The agent's rule for these
primitives is the same as for the Core context: per-sub-library,
not global.

| Surface | What it does | Why the agent must surface it explicitly |
| --- | --- | --- |
| Doorbell registration on the per-sub-library context | Lets the DPU-side backend react to host-side kernel driver activity (e.g. the host driver kicking a virtio queue) without busy-polling the PCIe surface | A first-app that omits the doorbell wiring will appear to load successfully — the host kernel driver may even bind — but no host-driver activity will produce any DPU-side reaction. The agent must explicitly verify the doorbell wiring before recommending a smoke run |
| DMA primitives for moving payload bytes between host memory and DPU memory under the emulated device's contract | Implements the actual data transfer the emulated device class demands (e.g. virtio descriptor payloads, raw PCIe BAR-mediated DMA for PCI Generic) | The DMA primitives the sub-library exposes are *its own* — they are not a substitute for the general-purpose `doca-dma/SKILL.md` library and they enforce the emulated device contract. The agent must not recommend hand-rolling the data transfer with `doca-dma` directly when the sub-library already gives the contract-correct primitives |


**Per-sub-library capability discovery — the only rule.** Each
sub-library exposes its own `doca_devemu_<sub>_cap_*` family.
Before assuming a feature bit, a maximum, or a device
characteristic is available, call the matching family against
the active `doca_devinfo` for the BlueField device the user is
emulating from. The DOCA 3.6 additions include the virtio-blk
queue-counter capability family and the virtio-fs
default-VF-type MSI-X, export-descriptor-length, and
PCI-controller-management capability families; query them
through the same pattern.

## Version compatibility

For the canonical DOCA version-detection chain, the four-way
match rule, NGC container semantics, and the
headers-win-over-docs rule, see
`doca-version/SKILL.md`. The body lives
there; this skill does not duplicate it.

**The Device Emulation-specific overlay** is:

- **Version handling is per-sub-library, not per-umbrella.**
  Each sub-library has its own `pkg-config` module installed
  by the DOCA host packages on the DPU side; the user's
  build manifest must reference the module for the sub-library
  they picked (per the sub-library selection table in [`##
  Capabilities and modes`](#capabilities-and-modes)). The
  exact per-sub-library module name lives in the public
  Device Emulation umbrella guide and the per-sub-library
  guides linked from it, reachable via
  `doca-public-knowledge-map/SKILL.md`;
  the agent should *route the user there to read it off the
  guide and off their own `pkg-config` install* rather than
  hardcoding a module name from memory.
- **Cap-query is the runtime authority per sub-library.** Per
  the cross-cutting rule in
  `doca-version CAPABILITIES.md ## Observability` (`doca-version/CAPABILITIES.md#observability`),
  the per-sub-library `doca_devemu_<sub>_cap_*` query against
  the active `doca_devinfo` is the runtime authority for *"is
  the emulation type I want supported on this BlueField + this
  DOCA install + this firmware"*. The public guides are the
  *promise*; the cap query is the *reality*. The four-way-match
  check (the chosen sub-library's `.pc` plus `doca-common.pc`
  plus `doca_caps --version`) per
  `doca-version CAPABILITIES.md ## Version compatibility` (`doca-version/CAPABILITIES.md#version-compatibility`)
  catches the partial-install case where the umbrella is
  installed but a sub-library is not.
- **The devemu public API gained additions in DOCA 3.6.** DOCA 3.6
  added public API families for devemu; the DOCA 3.5 devemu API
  surface remains available but is not the current API surface.
  Added families include the NVMe capability query family
  (`doca_devemu_nvme_cap_get_*`), the NVMe completion queue family
  (`doca_devemu_nvme_cq_*`), the NVMe device create-started
  attribute family (`doca_devemu_nvme_dev_create_started_attr_*`),
  the NVMe device event registration family
  (`doca_devemu_nvme_dev_event_*_register`), the NVMe submission
  queue family (`doca_devemu_nvme_sq_*`), the NVMe create/destroy
  family (`doca_devemu_nvme_*_create`, `doca_devemu_nvme_*_destroy`),
  the PCI DPU doorbell completion family
  (`doca_devemu_pci_dpu_db_completion_*`), the PCI TLP capability
  query family (`doca_devemu_pci_tlp_cap_*`), the NVMe device
  export/shm/state family, the PCI controller number family, the
  vblk DMA device add/remove family (`doca_devemu_vblk_*_dma_dev`),
  the vblk queue-counter capability query family
  (`doca_devemu_vblk_cap_is_*_queue_counter_supported`), the vblk
  queue counters family (`doca_devemu_vblk_queue_counters_*` plus
  the offload-engine queue-counters-list creation entry point), the
  vfs DMA device add/remove family (`doca_devemu_vfs_*_dma_dev`),
  the vfs capability query family (`doca_devemu_vfs_cap_*`), the
  vfs PCI controller info list family
  (`doca_devemu_vfs_create_pci_controller_info_list`), the vfs
  device create-started attribute family
  (`doca_devemu_vfs_dev_create_started_attr_*`), the vfs
  export/import family (`doca_devemu_vfs_dev_export*`), the virtio
  device enable/disable/state family
  (`doca_devemu_virtio_dev_*` state/enable/disable), the virtio
  queue counter getter family
  (`doca_devemu_virtio_queue_counters_get_*`), the vnet counters
  conversion entry point
  (`doca_devemu_vnet_counters_vq_as_virtio_queue_counters`), the
  vnet offload engine getter family
  (`doca_devemu_vnet_offload_engine_get_*`), and the 64-bit FUSE
  handler family
  (`doca_devemu_vfs_io_event_vfs_fuse_*_64_req_handler_register`).
  These families require DOCA 3.6. Developers must use the devemu
  public header for exact prototypes and constants for these
  families; do not hardcode them from memory or from older DOCA
  releases. The header is the same public Device Emulation header
  referenced in the headers-win-over-docs bullet below.
- **Headers in $(pkg-config --variable=includedir doca-common)
  win over docs.** Per the headers-win-over-docs rule in
  `doca-version/SKILL.md`, if a public
  Device Emulation doc page mentions a `doca_devemu_*` symbol
  that is not in the installed headers, the headers describe
  what *this* install can call. The agent must quote the
  headers (and the cap query), not the docs URL, when the two
  disagree.

## Error taxonomy

Device Emulation-specific overlays on the cross-library
`DOCA_ERROR_*` taxonomy. The cross-library taxonomy itself
lives in
`doca-programming-guide CAPABILITIES.md ## Error taxonomy` (`doca-programming-guide/CAPABILITIES.md#error-taxonomy`);
the rows below are the *Device Emulation surface* meaning that
the agent must disambiguate before falling back to the
cross-library response.

| Error | Device Emulation context where it shows up | Device Emulation-specific cause |
| --- | --- | --- |
| `DOCA_ERROR_BAD_STATE` | A lifecycle-restricted `doca_devemu_<sub>_*` call (data-path / runtime operations such as doorbell, DMA, or device-state calls) before `doca_ctx_start()` on the per-sub-library context, or after `doca_ctx_stop()` — configuration setters and event registration are *required* before start and are not this error; a configuration setter called *after* start is; tearing down the per-sub-library context while the host kernel driver is still attached | Lifecycle violation. Walk the call sequence against the lifecycle in `doca-programming-guide CAPABILITIES.md ## Capabilities and modes` (`doca-programming-guide/CAPABILITIES.md#capabilities-and-modes`); the most common case is destroying the per-sub-library context before the host kernel driver has been unbound or the emulated device removed. |
| `DOCA_ERROR_NOT_SUPPORTED` | Per-sub-library context create / start; the matching installed capability getter returning *not supported*; first feature-negotiation call (virtio-net / virtio-fs) | A false capability result establishes only that this active `doca_devinfo` cannot use that requested surface in the observed state. It does **not** by itself prove the firmware slot is disabled. Separately verify installed headers / module, BlueField generation support, and read-only current / next-boot firmware configuration before assigning the cause; then stop or route on the axis that failed |
| `DOCA_ERROR_NOT_PERMITTED` | Per-sub-library context create / start; first doorbell registration | Ambiguous: privilege, disabled or pending emulation config (`VIRTIO_NET_EMULATION_ENABLE` only for virtio-net, when present in the installed MFT), wrong device, or unsupported hardware/install. Do not infer one from the API error alone; apply the evidence map in [TASKS.md ## debug](TASKS.md#debug) Layer 7 and route any configuration mutation through `doca-hardware-safety/SKILL.md` |
| `DOCA_ERROR_INVALID_VALUE` | Per-sub-library configuration calls — device descriptor / device identity values, virtio feature-bit negotiation mismatches, queue sizing past the cap | The per-device descriptor the user supplied is malformed for the chosen sub-library, OR (virtio-net / virtio-fs) the host kernel driver and the emulated device disagreed at feature negotiation, OR a sizing parameter exceeds what the per-sub-library cap-query advertised. Re-read the cap-query baseline; for the virtio cases, re-check the feature set the user opted in to against what the cap-query reports as supported on this combo |
| `DOCA_ERROR_IO_FAILED` | Host ↔ DPU interaction after start — host kernel driver reads, writes, kicks; DMA primitives moving payload | The host-side driver interaction failed below the DOCA layer. Most common cause is the host's kernel driver did not bind cleanly to the emulated device (e.g. the host kernel does not ship the matching virtio driver, or the host's `lspci` does see the device but the driver bind failed); second most common is a host-side mmap / DMA address that the DPU-side DMA primitive could not resolve. Inspect the host-side `dmesg` and `lspci` for the emulated device; the fix is typically host-side rather than DPU-side |

The agent's rule: **never recommend a retry loop on
`DOCA_ERROR_*` without first identifying which of the rows
above is the cause**. None of the Device Emulation errors
above want a retry — every row points at investigation (env /
firmware / sub-library selection / feature negotiation /
host-side driver), not at retry.

## Observability

Device Emulation observability surface is **two-sided**: there
is a DPU-side observability surface (per-sub-library
context state, capability-query snapshots, DOCA logger events
on the DPU side) AND a host-side observability surface (the
host kernel's view of the emulated PCIe device — `lspci`, the
matching kernel driver's sysfs / debugfs entries, `dmesg`).
The agent must reach for both, not just one — an emulated
device that *appears to load* on the DPU side but is invisible
to the host's `lspci`, or visible but unbound to its driver,
is a half-deployment that the DPU-side surface alone cannot
fully diagnose.

Three primary signals the agent should reach for:

1. **DPU-side per-sub-library context state and logger.** The
   DPU-side context's state transitions (configure → start →
   running → stop → destroy), the per-sub-library doorbell /
   DMA primitives' observability hooks, and the DOCA logger
   on the DPU side (set `DOCA_LOG_LEVEL=trace` for first runs)
   are the primary DPU-side signals. Absence of a doorbell
   reaction when the host driver is clearly active should
   first be checked for a missing `doca_pe_progress()` in the
   DPU-side main loop, a doorbell registration wired against
   the wrong sub-library context, or an operation sent to the
   wrong queue / register.
2. **Per-sub-library capability snapshot at configure time.**
   The output of every `doca_devemu_<sub>_cap_*` query against
   the active `doca_devinfo` is a snapshot of *what the
   library + the hardware + the firmware said was possible*
   before any emulated device was created. Save it; if a
   later call returns `DOCA_ERROR_NOT_SUPPORTED` or
   `_INVALID_VALUE` the diff against this baseline is the
   bug.
3. **Host-side enumeration and kernel-driver state.** On the
   host side, `lspci` shows whether the emulated PCIe device
   is enumerated at all; the matching kernel driver's sysfs
   / debugfs entries show whether the driver bound to it; the
   host's `dmesg` shows what the kernel saw at bind time
   (virtio feature negotiation issues, DMA failures, BAR
   mapping issues). A DPU-side context that started cleanly
   but produced no host-side enumeration is most often a
   firmware-side enable that has not taken effect yet (a
   BlueField reset after the firmware-side flip is typically
   required; that reset is a hardware-state change routed through
   `doca-hardware-safety/SKILL.md`); a host-side enumeration without driver bind is
   most often a host kernel that ships no driver for the
   emulated class (the host kernel must have the matching
   driver, the DPU does not provide it).

DOCA 3.5 added five vnet counter query families for TX/VQ
error observability: TX VQ header-length errors, TX VQ
host-address errors, TX VQ LSO/GSO errors, TX VQ skipped
descriptors, and VQ error-handler-scheduled counts. Query
these through the `doca_devemu_vnet_counters_*` family
declared in the header that declares the devemu vnet counter
queries; treat them as the authoritative counter surface and
do not rely on older counter guidance that omits them.

DOCA 3.6 added vblk queue counters. Create the counters list
from the vblk offload engine, populate the list, and read the
qid, retry count, non-OK status count, header DMA fail count,
and status DMA fail count through the
`doca_devemu_vblk_queue_counters_*` family declared in the
devemu public header. Treat that family as the authoritative
vblk queue-counter surface; do not infer queue-counter values
from older vblk guidance that omits it.

DOCA 3.6 also added virtio queue counters. Obtain the virtio
queue counter view for a VQ index from the vnet counters with
`doca_devemu_vnet_counters_vq_as_virtio_queue_counters`, then
read doorbells handled, heads completed, heads fetched, and
MSI-X raised through the
`doca_devemu_virtio_queue_counters_*` family declared in the
devemu public header. Treat that family as the authoritative
virtio queue-counter surface; do not infer virtio
queue-counter values from older virtio guidance that omits
it.

For cross-cutting observability primitives
(`--sdk-log-level`, the `DOCA_LOG_LEVEL` env var, the trace
build flavor) see
`doca-debug CAPABILITIES.md ## Observability` (`doca-debug/CAPABILITIES.md#observability`).
For the install-tree observability (logger names, package
layout, sample tree) defer to
`doca-public-knowledge-map/SKILL.md`.

## Safety policy

> **Overlay on the bundle-wide hardware-safety meta-policy.** The rules below are this skill's per-artifact overlay on the cross-cutting rules in `doca-hardware-safety` CAPABILITIES.md ## Safety policy (`doca-hardware-safety/CAPABILITIES.md#safety-policy`) (specifically ### Per-artifact overlay pattern (`doca-hardware-safety/CAPABILITIES.md#per-artifact-overlay-pattern`)). When the two layers disagree, the stricter wins; when either layer says STOP, the agent stops.

Device Emulation's safety surface is **dual-axis-driven AND
host-driver-driven**. The three most common Device Emulation
first-app failures are (1) the BlueField firmware does not
have the chosen emulation type enabled; (2) the DPU-side
process lacks the privilege required for PCIe-level emulation;
and (3) the host's kernel does not ship the standard driver
for the emulated device class the user picked, or the host's
kernel ships it but it failed to bind for a feature-
negotiation reason. The agent's job is to verify all three
before any `doca_devemu_<sub>_*` create call, not after the
first `DOCA_ERROR_NOT_PERMITTED` or first silent host-side
non-enumeration.

**Device-state changes are hardware-safety-gated.** The DOCA 3.6 virtio device state family (`doca_devemu_virtio_dev_*` enable, disable, and event-state-change registration functions declared in the installed devemu header) and the NVMe device enable / disable entry points (see the NVMe sub-library surface in [`## Capabilities and modes`](#capabilities-and-modes); exact names in the installed devemu header) change the emulated device's runtime state as the host sees it. Before any code or run task calls an enable, disable, or state-change registration function, the agent must route the operation through `doca-hardware-safety/SKILL.md` and obtain its approval; do not treat these as ordinary library calls.

The **env-precondition matrix** the agent must walk for any
new Device Emulation setup:

| Precondition | What must be true | How the agent verifies | Where to fix |
| --- | --- | --- | --- |
| BlueField generation supports the chosen sub-library | The BlueField generation actually carries support for the emulation type the user picked (PCI Generic / virtio-net / virtio-fs / virtio-blk / NVMe); not every BlueField generation supports every sub-library | The matching `doca_devemu_<sub>_cap_*` against the active `doca_devinfo` returns supported; the BlueField hardware generation is on the public umbrella's *supported BlueField generations* list (route to `doca-public-knowledge-map/SKILL.md` for the per-sub-library guide) | `doca-setup/SKILL.md` for the env-side BlueField identification; this is **not** a code fix — if the hardware does not support the sub-library, the answer is *use a different sub-library or different hardware*, not a code change |
| BlueField firmware has the matching emulation type enabled | Device emulation requires firmware configuration for the selected emulation type; this is **not a casual setting** and not flipped during normal BlueField operation | Run read-only `mlxconfig -d <bdf> q` and inspect both current and next-boot values using the exact field documented by the installed MFT / matching public guide. `VIRTIO_NET_EMULATION_ENABLE` may be used only for virtio-net and only when documented / present. A false library capability is not proof that configuration is disabled; independently check hardware support, installed headers / module, and firmware configuration | Read via `doca-setup/SKILL.md`; any write or reset routes through `doca-hardware-safety/SKILL.md`. If the exact field cannot be verified, stop rather than inventing one |
| DPU-side process privileges | The DPU-side process running the user's `doca_devemu_<sub>_*` code can perform PCIe-level emulation; this is privileged and typically requires sudo on the DPU side (the DPU-side baseline is stricter than host-side `doca_dev` access because exposing a PCIe device is a privileged operation) | The DPU-side process can open the target `doca_dev`; the user is either running with sudo on the DPU or is a member of the DPU-side group the public install profile grants the privilege to | `doca-setup/SKILL.md` for the DPU-side privilege; do **not** modify the program to silence the failure |
| Host kernel ships the standard driver for the emulated device class | The host kernel must include the standard kernel driver for the emulated device class the user picked: the upstream virtio-net driver for a virtio-net emulation, the upstream virtio-fs driver for a virtio-fs emulation, the upstream virtio-blk / `nvme` driver for those emulations; for PCI Generic, the host driver or access mechanism the user supplies for its custom contract | **Before creation (precondition, checkable without the emulated device):** on the host, `modinfo <driver module>` resolves (or the driver is built in per the host kernel config) — this proves the driver is *available*, not that it will bind. **After start (a test result, not a precondition):** `lspci` on the host shows the emulated device and the matching kernel driver's sysfs entry shows the driver bound; host-side `dmesg` around the moment the DPU started the context is the cheapest place to see the bind succeed or fail ([TASKS.md ## configure](TASKS.md#configure) step 8 / [TASKS.md ## test](TASKS.md#test)) | Host-side fix: the user's host kernel must ship (or load via a module) the matching standard driver. This is **not a DOCA-side fix** — the host kernel ships the driver, the DPU does not provide it. If the user is on a stripped host kernel without the matching driver, the answer is to load the matching kernel module, not to modify the DPU-side program |
| Single-emulated-device smoke succeeded before scaling | A trivial emulated-device setup (one device, one queue if applicable, one DPU-side context, one host-side driver bind, basic operation working) before any sophisticated backend or multi-device deployment is attempted | Walk the smoke step in [TASKS.md ## test](TASKS.md#test) step 1; a smoke that fails identifies env-side / firmware-side / sub-library-selection / host-driver gaps cheaply, before any backend design effort is wasted | Diagnose the smoke failure first; do NOT scale a broken smoke into a complex multi-device deployment |

**Configuration shape.** *Mandatory* configurations before
any `doca_ctx_start()` on the per-sub-library context: the
chosen sub-library's emulated-device context must be created
against a `doca_dev` whose BlueField firmware has the
matching emulation type enabled; the per-sub-library doorbell
/ DMA primitives must be wired; the per-sub-library
capability queries (`doca_devemu_<sub>_cap_*`) must agree
that the deployment is supported on this combo; the per-
sub-library feature negotiation (virtio-net / virtio-fs only,
where the host driver negotiates features with the emulated
device) must be set up before the host kernel driver attempts
to bind. *Optional* configurations (per-device queue tuning,
per-device user-data) ride on top of the same cap-query rule.

**Choosing the library does not preclude later choosing a
service.** A user who starts with `doca-devemu`
and discovers they would rather adopt the packaged DOCA SNAP
Service or DOCA Virtio-net Service can do so — the services
are built on top of the same library and the firmware-side
preconditions are the same. The agent should surface this
escape hatch when the user's intent reveals a packaged
solution would suit them better; conversely, the agent should
surface this library path when a user trying to adopt a
service discovers the service does not implement what they
need and they will have to write a custom backend.

**Lifecycle ordering is per-sub-library.** The per-sub-library
context follows the universal DOCA Core teardown order on top
of the `doca_dev`; out-of-order teardown surfaces as
`DOCA_ERROR_BAD_STATE`. The Device Emulation-specific
addition is the host-driver-attached state: tearing down the
per-sub-library context while the host kernel driver is still
attached to the emulated device may leave the host side with
a half-removed PCIe surface that produces noisy `dmesg`
output on the host until the next BlueField reset. The agent
must surface this ordering explicitly — instruct the user to
detach the host kernel driver (or unload the host kernel
module) before tearing down the DPU-side context, and to
destroy emulated devices before destroying their parent
per-sub-library context.

**This skill does not define a backend.** `doca-devemu`
*provides the framework* for emulated PCIe devices; it does
not implement a specific storage backend, packet processor, or
filesystem. When the user asks *"what backend should I
write"*, the agent must refuse to invent backend bodies and
must route the user to the public DOCA Device Emulation
umbrella guide via
`doca-public-knowledge-map/SKILL.md`
and to the user's own domain expertise.

## Deferred topic boundaries

This skill scopes itself to the **library** umbrella across
the five sub-libraries covered end-to-end here. Adjacent topics the agent will
get asked but should route elsewhere:

- **DOCA SNAP Service** — packaged NVMe / virtio-blk storage
  daemon built on top of this library. Out of scope; route via
  `doca-public-knowledge-map/SKILL.md`
  to the DOCA SNAP Services guide. The library is the
  building block; the service is the packaged solution and is
  a different artifact than what this skill covers.
- **DOCA Virtio-net Service** — packaged virtio-net daemon
  built on top of this library's virtio-net sub-library. Out
  of scope; route via
  `doca-public-knowledge-map/SKILL.md`
  to the DOCA Virtio-net Service guide. Same library-vs-service
  distinction as SNAP above.
- **Host kernel drivers for the emulated device class**
  (upstream virtio-net, virtio-fs, virtio-blk drivers, the
  host's generic PCIe driver model) — outside DOCA entirely.
  Route to the upstream Linux kernel documentation; this skill
  assumes the host kernel ships the matching driver.
- **Designing the backend itself** (the storage backend body,
  the packet-forwarding logic, the filesystem implementation)
  — outside this skill. Route via
  `doca-public-knowledge-map/SKILL.md`
  to the public DOCA Device Emulation umbrella guide and the
  per-sub-library guides for sub-library-specific guidance;
  the backend body itself is the user's domain expertise.
- **Standard NIC behavior on the BlueField data path**
  (`doca-flow/SKILL.md` +
  `doca-eth/SKILL.md` territory) — outside this
  skill. Device Emulation is for *custom* emulated PCIe
  devices; Flow + Eth are for the BlueField's existing NIC
  personality.
- **General-purpose host ↔ DPU memory copies**
  (`doca-dma/SKILL.md`) — outside this skill.
  The per-sub-library DMA primitives in Device Emulation are
  contract-correct for the emulated device class; for raw
  general-purpose host ↔ DPU memcpy outside the emulation
  contract, DMA is the right library.
- **Host ↔ DPU control-plane messaging that does NOT involve
  the host seeing a new PCIe device class**
  (`doca-comch/SKILL.md`) — outside this
  skill. Comch is an explicit host ↔ DPU IPC over PCIe;
  Device Emulation hides the DPU behind a real-looking PCIe
  device that uses the host's standard driver path.
- **DOCA Core context and progress engine internals** —
  owned by
  `doca-programming-guide/SKILL.md`.
  This skill *uses* the Core lifecycle; it does not redefine
  it.
- **Cross-cutting `DOCA_ERROR_*` taxonomy** — owned by
  `doca-programming-guide CAPABILITIES.md ## Error taxonomy` (`doca-programming-guide/CAPABILITIES.md#error-taxonomy`).
  This skill adds the Device Emulation overlay, not the
  taxonomy itself.
- **Cross-cutting debug ladder** (install / version / build /
  link / runtime / program / driver) — owned by
  `doca-debug ## debug` (`doca-debug/TASKS.md#debug`).
  This skill's `## debug` redirects there for layer 1-4;
  layers 5-7 carry the Device Emulation-specific overlay
  (including the firmware-side emulation-type enable route,
  the sub-library mis-selection diagnosis, and the host-kernel-
  driver bind state).
