---
license: Apache-2.0
name: doca-flow-tune
description: >
  Use this skill when the user is tuning a live or captured `doca-flow`
  pipeline with `doca_flow_tune` — snapshotting pipe / counter / KPI
  state, picking a tuning axis (rule placement, resource hints / table
  sizing, HW-offload mode) and a matching measurement (rule-install
  rate, lookup latency, hardware-counter delta), running offline or
  online (read-only or state-changing) modes, reading the dumper CSV /
  analyze JSON / visualize mermaid, or applying a recommendation back
  into the Flow program. Trigger even when the user does not explicitly
  mention "doca_flow_tune" — typical implicit phrasings include "Flow
  rule-install rate is low on BlueField", "table sizing looks wrong for
  this pipe", "tune visualize step is empty", "before/after counters
  don't move", or "which doca-flow knob does this recommendation hit".
  Refuse and route elsewhere for writing the doca-flow
  application, DOCA install, or streaming Flow telemetry — those belong
  to other skills.
metadata:
  author: NVIDIA <doca-feedback@nvidia.com>
  kind: tool
  doca_version: "3.6"
  tags: "doca, flow, tune"
compatibility: >
  Requires DOCA SDK (a local install at /opt/mellanox/doca, the NGC DOCA
  container, or a remote DOCA host) on Linux (Ubuntu 22.04/24.04 or
  RHEL/SLES) with a BlueField DPU or ConnectX NIC attached, plus a
  running or captured `doca-flow` application to observe. On the user's
  DOCA host, reads the user's local install via `pkg-config doca-flow`
  and the installed `/opt/mellanox/doca/tools/doca_flow_tune`. The
  validation steps require a live DOCA install.
---

# DOCA Flow Tune (`doca_flow_tune`)

> **Host checks.** Commands here that inspect the user's DOCA host (listing or reading `/opt/mellanox/doca`, release files such as `/etc/mlnx-release` or `/etc/nvidia/bf-release`, `/dev/mst`) or reach the BlueField (RShim, SSH, BMC) are for that host. Run them yourself only if the user confirms you are on it; otherwise answer from this skill, give the commands for the user to run, and treat values you can't see as unknown.

> **Scope gate.** `doca_flow_tune` only observes and recommends on
> pipelines a `doca-flow` program has already created; it never creates
> ports or pipes. Writing, initializing or building a `doca-flow`
> application (ports, a 5-tuple pipe, forwarding to a representor, meson)
> belongs to `doca-flow/SKILL.md`, layered on
> `doca-programming-guide/SKILL.md` for the build. Route it there by name
> and stop: no tune JSON config, tune run, snapshot or tuning workflow is
> part of that answer. Synthetic rule-rate benchmarking is also not this
> tool; it measures the user's own pipeline.

## When to load this skill

Load this skill to run `doca_flow_tune` against a running or planned `doca-flow` application:

- choosing the role: offline analyze or visualize, online dump or monitor, or attach to the app
- choosing the tuning axis: rule placement, resource hints and table sizing, or offload mode
- acting on its recommendations with explicit confirmation
- debugging attach failures

Writing the Flow program itself belongs to `doca-flow`.

## Examples

- **"Flow rule-install rate is low on BlueField."** — in scope. Capture a
  monitor-mode baseline, then pick one tuning axis.
- **"Online attach fails, outputs directory stays empty, app is up."** —
  attach-failed layer; see *Core answers*.
- **"Analyzer says increase the table size, but the program hard-codes
  it."** — recommendation-unactionable layer; see *Core answers*.
- **"Write a new doca-flow app from scratch."** — not this skill; route
  to `doca-flow/SKILL.md` + `doca-programming-guide/SKILL.md`.

## Instructions

**Core answers (answer these directly).** Errors are classified in the
layer order of [CAPABILITIES.md ## Error taxonomy](CAPABILITIES.md#error-taxonomy):
config-syntax → attach-failed → pipe-not-found → measurement-unsound →
recommendation-unactionable → version → cross-cutting.

- **Online attach fails / `outputs_directory` stays empty.** First rule
  out config-syntax (every JSON field exists in the guide's
  configuration-file example and the installed `--help`). Then classify it
  as the **attach-failed (online mode)** layer: confirm the live Flow
  application is up by its own check (`doca-flow TASKS.md ## test`);
  confirm `network.server_uds` in the tune JSON config matches the socket
  path the application actually uses (the application owns that socket);
  check filesystem permissions on the socket and the namespace boundary
  (tool and app in different containers / mount namespaces cannot see the
  same socket). Re-attempt only after one concrete correction, at most 2
  times; looping on the dumper will not produce different output. Also
  check for a tune binary from a different DOCA train than the app's
  linked library (`pkg-config --modversion doca-flow` vs the tune
  `--version`). Never delete or re-permission the app's socket to force
  attach. Green: the dumper CSV, analyze JSON and visualize mermaid land
  in `outputs_directory`.
- **Analyzer recommends a bigger table but the program hard-codes the
  size.** That is the **recommendation-unactionable** layer, not a tool
  bug: propose a minimum-diff Flow-program change via
  `doca-flow TASKS.md ## modify` that exposes the knob, get the user's
  explicit confirmation of that specific recommendation before changing
  the program, then re-run the tune session (do not loop on the tool).
  **An empty before/after diff** means the change did not deploy, or the
  before-leg was captured after the change: re-confirm the running app
  version and re-capture the before leg from a known pre-change state. If
  a second confirmed attempt is still non-green, restore the pre-change
  snapshot via `doca-flow TASKS.md ## rollback` and escalate; there is no
  third attempt.

Open [TASKS.md](TASKS.md) for configure / run / test / modify / debug
procedures and [CAPABILITIES.md](CAPABILITIES.md) for modes, error layers
and safety rules; opening both is fine when a question spans them.

> **Command surface (DOCA 3.5 public Flow Tune guide).**
> `doca_flow_tune` is a single binary whose **role on a given
> invocation is determined by which of three top-level
> commands** the user picks — `monitor`, `analyze`,
> `visualize` (confirm with `--help` on the installed
> version); use only the commands the public guide and the
> installed `--help` list.
> Counter dumping is part of `monitor` (`--enable-dump`, or the
> `background` sub-command for dumping without screen output),
> not a separate command; `analyze` accepts the `export` and
> `packet-trace` sub-commands (hyphenated). `monitor` and
> `analyze` run the binary in **server-attached online mode**
> against a live `doca-flow` application reached over a Unix-
> domain socket whose path lives in `network.server_uds` of the
> JSON configuration file; `visualize` (and offline
> analysis of a previously exported pipeline file) runs in
> **offline / captured-snapshot mode** against JSON / CSV files
> the online commands previously dropped into the
> configured `outputs_directory`. The rest of this skill (and
> the capabilities companion / the tasks companion)
> uses the legacy *"server role / online mode / offline mode"*
> framing — that framing is internally consistent with the
> command surface here: *server role* = a server-attached
> online command (`monitor`, `analyze export` / `analyze
> packet-trace`); *online mode* = any of those; *offline mode* =
> `visualize` over captured files. Treat the command name as the
> primary handle; treat *server/online/offline* as the
> downstream behavioral consequence of the subcommand pick.

**Where to start:** Open the tasks companion at `## configure` for the
three-axis decision (target Flow pipeline × tuning axis × measurement)
and the mode pick, then `## run` for snapshot → analyze → visualize, then
`## test` for the smoke-before-bulk overlay before applying any
recommendation to the Flow program. If DOCA is not installed, route to
`doca-setup/SKILL.md`; if there is no running `doca-flow` application
yet, route to `doca-flow/SKILL.md`.

## Audience

Operators, performance engineers, `doca-flow` developers and agents who
characterize or improve a running `doca-flow` pipeline on their own
install. Not for debugging the tool's source, not a substitute for the
live public DOCA Flow Tune guide, not the place to learn the `doca-flow`
API, not a synthetic benchmark. One binary (plus analyzer / visualizer
scripts and JSON templates) carries both the historical server and
client roles; there is no API to link against.

## What this skill deliberately does not ship

No verbatim flag / subcommand / JSON-field inventories quoted as the
contract (the installed `--help` and the public guide's configuration-file
example are the source of truth), no pre-baked example output or tuning
recommendations, no wrappers or parsers, and no `samples/`, `templates/`
or `reference/` subtree.

## Loading order

1. Confirm the user wants to invoke `doca_flow_tune` against an existing
   `doca-flow` pipeline (see the scope gate above).
2. For observed state, roles, the three-axis model, version overlay, error
   taxonomy and safety posture, see [CAPABILITIES.md](CAPABILITIES.md).
3. For `install`, `configure`, `build`, `modify`, `run`, `test`, `debug`
   and `use`, see [TASKS.md](TASKS.md).

## Related skills

- `doca-flow/SKILL.md` — the base library whose pipeline this tool
  observes; recommendations route back into that program.
- `doca-public-knowledge-map/SKILL.md` — the public DOCA Flow Tune guide.
- `doca-version/SKILL.md`, `doca-debug/SKILL.md`, `doca-setup/SKILL.md`,
  `doca-structured-tools-contract/SKILL.md`,
  `doca-hardware-safety/SKILL.md`.
