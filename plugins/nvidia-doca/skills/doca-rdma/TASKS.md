# DOCA RDMA workflows

**Where to start:** The verbs run `configure → build → modify → run
→ test → debug`. Skip ahead only when the user is already past a
verb. After `## modify` changes source, rerun `## build` before `## run`. The `## test` verb is an iterative loop (capability check →
permission check → bidi smoke → completion drain → loop back if the
permission set or task set changed), not a one-shot pass — see the
eval-loop overlay in `## test` below.

Read this file when the loader sent you here from
[SKILL.md](SKILL.md). For the underlying capability matrix, version
compatibility, error taxonomy, observability surface, and safety
policy that these workflows assume, see
[CAPABILITIES.md](CAPABILITIES.md). For where to find docs, the
installed DOCA layout, or release notes, route through
`doca-public-knowledge-map/SKILL.md`.

Each verb below describes the **shape of the workflow**, not a
copy-paste recipe. The agent’s job is to walk the user through the
steps in order, verifying preconditions before recommending the next
call.

## configure

Goal: bring up a DOCA RDMA context on a host or BlueField and confirm
both sides are in a state where data-movement tasks are meaningful.

Core order, named in full every time: create → configure → start →
connect → use → stop → destroy. Task configuration and permission
setting belong in configure and MUST finish before `doca_ctx_start()`.
Connect is its own step after start; do not fold it into use.

Steps the agent should walk the user through:

1. **Confirm the installed DOCA version.** Use the procedure in
   `doca-setup CAPABILITIES.md ## Version compatibility` (`doca-setup/CAPABILITIES.md#version-compatibility`).
   Quote the version observed (`pkg-config --modversion doca`,
   then `doca_caps --version`); do not assume "latest".
2. **Discover the device capability surface for RDMA.** Run
   `doca_caps --list-devs` (`doca-caps/SKILL.md`)
   to see which devices have RDMA capability, then run the
   per-`doca_devinfo` `doca_rdma_cap_*` queries against the candidate
   device. Record the link layer the active port already exposes
   (**IB** or Ethernet/**RoCE**) separately from the DOCA RDMA
   transport type (**RC** or **DC**, with DC alpha and restricted as
   described in the capabilities matrix). IB / RoCE is not an
   argument to `doca_rdma_set_transport_type()`. Also record which
   task types are supported for the selected transport and what
   `doca_rdma_cap_get_max_*` returns for the queue / buf-list sizes.
   The capability matrix to compare against lives in
   [CAPABILITIES.md ## Capabilities and modes](CAPABILITIES.md#capabilities-and-modes).
3. **Decide the connection method.** Name all three: RDMA CM
   (callback-driven), bridge / OOB (if the app has its own control
   channel), gRPC / OOB. The pick decides the next-step code shape;
   the trade-off matrix lives in
   [CAPABILITIES.md ## Capabilities and modes](CAPABILITIES.md#capabilities-and-modes)
   connection-methods table. Do not pick *for* the user when their
   intent is ambiguous — ask.
4. **Configure the RDMA instance.** Mandatory before
   `doca_ctx_start()`: enable at least one task type
   (`doca_rdma_task_*_set_conf`); set permissions
   (`doca_rdma_set_permissions`); set the mmap permissions
   (`doca_mmap_set_permissions`): Read needs local-read + RDMA-read,
   Write local-write + RDMA-write, and the peer exports it with
   `doca_mmap_export_rdma()`; see the matrix in [CAPABILITIES.md ## Safety policy](CAPABILITIES.md#safety-policy).
   Optional but commonly needed: `doca_rdma_set_transport_type()`,
   `doca_rdma_set_max_num_connections()`, `doca_rdma_set_*` queue
   sizes. Then `doca_ctx_start()`, then connect with the method from
   step 3, then use. Never connect or submit before start; tear-down
   is stop then destroy.
5. **Sanity check before any task submission.** Confirm with the
   user: which side is requesting work (Read/Write originator), which
   side is exporting memory (`doca_mmap_export_rdma()`), which
   transport, which connection method. If any of those are unclear,
   stop and ask — do not invent.

If any step fails with a `DOCA_ERROR_*`, route through the error
taxonomy in [CAPABILITIES.md ## Error taxonomy](CAPABILITIES.md#error-taxonomy)
before retrying. Configure retries share the **single iteration
counter and identity** defined in [`## test`](#test) — an unchanged
iteration in `## configure` and one in `## test` count against the
same budget of two; there is no separate configure counter. In short:
an iteration is "unchanged" when the same `DOCA_ERROR_*` family,
failing call, lifecycle / connection state and capability answers
recur for the same device, transport, task set, permission set and
connection method. Stop after two consecutive unchanged iterations
(across either verb) and escalate to `doca-debug/TASKS.md#debug`
with the captured evidence instead of retrying indefinitely; the
full identity definition is at the end of [`## test`](#test).

## build

Goal: produce a binary that links DOCA RDMA against the user's
installed DOCA, using the canonical cross-library build pattern.

The build pattern for any DOCA C/C++ consumer is **identical** across
libraries — `pkg-config` for include + link flags, meson or CMake as
the build system — and is fully documented in
`doca-programming-guide TASKS.md ## build` (`doca-programming-guide/TASKS.md#build`).

**Step 0 — resolve the pkg-config module (do this first; do not assume).**
DOCA RDMA is normally delivered inside the **umbrella `doca`** pkg-config
module; split installs may expose a per-library module. Resolve the actual
module on the target before writing any build file:

1. Make sure pkg-config can see DOCA. If `pkg-config --exists doca`
   fails, discover the install's pkgconfig directory first with
   `find /opt -name 'doca*.pc' -path '*/pkgconfig/*'` (the pattern
   matches both the umbrella `doca.pc` and per-library `doca-*.pc`
   files), then prepend
   that discovered directory to `PKG_CONFIG_PATH`.
2. List what actually exists: `pkg-config --list-all | grep -i doca`.
   Use the **most specific RDMA module that exists** if a split install
   exposes one; otherwise use the umbrella **`doca`** (the normal case).
   The public RDMA header is `doca_rdma.h` and the shared object is
   `libdoca_rdma.so` regardless of which `.pc` resolves them.

> **Guardrail — DOCA is the deliverable, not "any RDMA".** If
> `pkg-config doca-rdma` (or any `--libs`/`--cflags` probe) fails, the
> cause is almost always a wrong module name or an unset
> `PKG_CONFIG_PATH` — **fix that**. Do **NOT** silently fall back to
> raw `libibverbs` / `librdmacm` / RDMA-CM and hand-roll a verbs
> program. That technically moves bytes but abandons DOCA entirely,
> which defeats the purpose of this work. A build that does not link
> `libdoca_rdma` is a failed DOCA-RDMA build — troubleshoot the module
> resolution above (and escalate via the error taxonomy) instead of
> bypassing DOCA.

**Concrete path — build the shipped DOCA RDMA sample pair first.**
Before writing any new code, start from the samples the DOCA RDMA
guide ships under `$(pkg-config --variable=prefix doca)/samples/doca_rdma/` (substitute the module
resolved in Step 0; verify the prefix with
`pkg-config --variable=prefix doca` before using it in any path). Each
sample directory holds `<name>_sample.c`, `<name>_main.c`, and
`meson.build`. The pairs are:

| Pair (run both) | Pattern | When to pick it |
| --- | --- | --- |
| `rdma_receive` + `rdma_send` | Two-sided send/receive | The first pair to build; it is also the `## test` smoke |
| `rdma_write_responder` + `rdma_write_requester` | One-sided write | Data must land in the peer's memory without a posted receive |
| `rdma_read_responder` + `rdma_read_requester` | One-sided read | The requester pulls data from the peer's exported memory |
| `*_immediate` variants | Same, plus a 32-bit immediate value | Only when the user needs the immediate value |

1. `ls "$(pkg-config --variable=prefix doca)/samples/doca_rdma/"` — quote the pairs this
   install actually ships before naming one.
2. `pkg-config --modversion doca` (or `doca-rdma` only when Step 0
   found that split module) — record the version next to the build.
3. Build each side out of tree with meson + ninja, as the guide
   documents: `cd "$(pkg-config --variable=prefix doca)/samples/doca_rdma/rdma_receive"`,
   `meson /tmp/build-rdma-receive`, `ninja -C /tmp/build-rdma-receive`;
   repeat for `rdma_send` into its own build directory. The binary is
   `doca_<sample_name>` in that build directory. Never edit files
   under `$(pkg-config --variable=prefix doca)/samples/` or leave build directories
   there — when the user's intent needs a code change, copy the whole
   samples tree to a workspace first so the shared helper files still
   resolve, and edit and build the copy.
4. Prove the routing on the exact binary you will run, as its own
   unfiltered command: `ldd /tmp/build-rdma-send/doca_rdma_send`, and
   read the `libdoca_rdma.so => …` line in the full output. No such
   line means this is not a DOCA RDMA build — fix the build; do not
   switch to another tool.

This skill carries only the RDMA-specific overlay:

| Slot | Value for RDMA | Why it matters |
| --- | --- | --- |
| `pkg-config` module name | `doca-rdma` when `pkg-config --exists doca-rdma` succeeds, otherwise the umbrella `doca` (verify per Step 0) | The `.pc` that resolves the RDMA cflags/libs on current DOCA host packages |
| Required runtime libs | whatever `pkg-config --libs doca` reports — it pulls in `libdoca_common`, `libdoca_rdma`, and the device-side providers | RDMA depends on Core + the rdma transport providers shipped with DOCA |
| Header check | `doca_rdma.h` resolvable under the include directory `pkg-config --cflags doca` reports (do not hardcode the include path — the install layout can move) | If `--cflags` resolves but `doca_rdma.h` is missing, the install is partial |
| Minimum required DOCA version | Query with `pkg-config --modversion doca`; never hardcode in build files | Cross-version build/runtime mixing breaks per [CAPABILITIES.md ## Version compatibility](CAPABILITIES.md#version-compatibility) |

For non-C consumers (Rust, Go, Python), the link surface is the same
`*.so` files (cgo `#cgo pkg-config: doca`, Rust `pkg-config` crate on
`doca`, etc.); the FFI wrapper layer is the language-specific binding
and is out of scope for this skill — but the slots above (and the
guardrail) are still the load-bearing inputs the wrapper needs.

## modify

Goal: take a shipped DOCA RDMA sample as the verified starting point
and apply a minimum-diff modification to express the user's intent.

**Non-C languages (Go / Rust / Python): this is still the right verb.**
Do not reimplement RDMA in raw libibverbs to avoid C. Start from the
shipped sample under
`$(pkg-config --variable=prefix doca)/samples/doca_rdma/<name>/`
(substitute the module resolved in `## build` Step 0),
then expose its entry points (e.g. the sample's send/receive or
write/read driver functions) through a **thin** FFI shim — for Go, one
small `*.c`/`*.h` pair compiled via `#cgo pkg-config: doca` calling the
sample functions, with `main.go` orchestrating. This keeps the verified
DOCA datapath intact and links `libdoca_rdma`; it is a single small
wrapper, not a full re-binding of the DOCA API.

The universal modify-a-shipped-sample workflow lives in
`doca-programming-guide TASKS.md ## modify` (`doca-programming-guide/TASKS.md#modify`).
Use it as-is. The RDMA-specific overlay is the *modify-from-sample
schema fill* — the five slots the agent must elicit from the user
before recommending any code-level edit:

| Slot | What the agent asks the user | RDMA-specific consideration |
| --- | --- | --- |
| 1. Starting sample | Which sample under `$(pkg-config --variable=prefix doca)/samples/doca_rdma/` (using the resolved module)? | Pick the closest in *task direction* (one-sided vs two-sided) and *connection method* (CM vs bridge vs OOB) to the user's intent. Do NOT bridge across both axes — a smaller diff is always safer than a re-architecture |
| 2. Task types added or removed | Which task types from the eleven? | Each added type needs its own `doca_rdma_task_*_set_conf` call before `doca_ctx_start()`, plus its matching mmap-permission flags |
| 3. Permission changes | Which mmap / RDMA permissions change? | Refer to the permission matrix in [CAPABILITIES.md ## Safety policy](CAPABILITIES.md#safety-policy); over-broad permissions are a silent security regression |
| 4. Connection method | Change CM → bridge or vice versa? | This is a re-architecture, not a tweak. If yes, recommend the user start from the sample that already uses the target method instead of patching one over |
| 5. Transport / connection sizing | Change transport type or `max_num_connections`? | If yes, re-run the capability queries from `## configure` step 2; transport-type support is device-conditional |

The agent emits an *intent description + the five filled slots*; the
*actual* unified diff against the sample source is produced by the
user (this bundle has no diff renderer). Fallback: if the user cannot
produce the diff, the agent generates a concrete unified diff against
the sample source the user read on disk, limited to the five slots,
and presents it for review; the user applies it (or directs the agent
to apply it with `patch -p1` in the copied workspace tree, never under
the install prefix). Do not proceed to `## build` without a diff the
user has reviewed. The agent must walk
the user through the diff line-by-line against the sample source
they read on disk, and have the user paste back the result for
validation. Modify is complete only when (1) all five slots match
the edited sample, (2) the resulting binary links DOCA RDMA
(`libdoca_rdma` is present in the resolved link/runtime dependency
surface), and (3) the edited sample builds successfully with the
install-resolved `pkg-config` flags.

## run

Goal: actually execute the built binary against the user's installed
DOCA on a host or BlueField, including a peer to connect to.

Steps the agent should walk the user through:

1. **Confirm the peer is reachable.** RDMA needs a peer; running the
   binary on one side alone produces a misleading hang. Either both
   sides are on networks that route IB or RoCE to each other, **or**
   both run as local processes on a single host over the same
   `doca_dev` (see *Two peers on one box* below) — the latter is the
   right first-run smoke test when only one BlueField / NIC is on hand.
2. **Run the side that listens first.** Server (RDMA CM) or
   accept-side (bridge / OOB) must be running and at the
   *connection-listening* state before the client / connect-side
   starts. Confirm with the user which side is which.
3. **Capture the structured log.** Set `DOCA_LOG_LEVEL=trace` for
   the first run (see `doca-debug CAPABILITIES.md ## Observability` (`doca-debug/CAPABILITIES.md#observability`)).
   This is the cheapest way to make the lifecycle and connection
   state transitions visible on first failure.
4. **Capture the completion events on the PE.** A run that produces
   no completion events but doesn't error is almost always a missed
   `doca_pe_progress()` call. Confirm the progress engine is being
   driven on both sides.

**Two peers on one box (only one BlueField / NIC available).** A
peer does *not* have to be a second host. Run the responder /
receiver and the requester / sender as **two separate processes**
on the same active port (`-d <ibdev>`), or across two ports, or
host ↔ BlueField. Two processes on one port still move the bytes
through the NIC. What does **not** count is a same-process,
same-buffer loopback, or a client / server pointed at `127.0.0.1` /
`localhost`. Exchange connection details with the samples' own
arguments (DOCA 3.5 RDMA guide, common sample arguments):

- **Out-of-band descriptor files (default).** `-ld` /
  `--local-descriptor-path` is where a side writes its own
  descriptor; `-re` / `--remote-descriptor-path` is where it reads
  the peer's; the one-sided read/write samples also take `-m` /
  `--mmap-descriptor-path` for the peer's exported mmap. On one box
  the receiver's local path is the sender's remote path and vice
  versa. Start the responder / receiver first, then the requester /
  sender. **Across two hosts** (or host ↔ BlueField Arm) the
  descriptor files are not shared automatically: each side's `-ld`
  file must be copied to the path the peer passes as `-re` (and the
  `-m` mmap descriptor likewise) before Enter is pressed on that
  peer — for example with `scp` over the management network or a
  shared filesystem both sides can read. Confirm the copied file is
  complete (same size / `sha256sum` on both sides) before pressing
  Enter; a stale descriptor from an earlier run produces a
  connection failure, not a clear error.
- **RDMA CM.** `-cm` / `--use-rdma-cm` on both sides; the listener
  takes `-lp` / `--listen-port`, the connector takes `-sa` /
  `--server-addr` with `-sat` / `--server-addr-type` (IPv4, IPv6, or
  GID). Use the port's own IP or GID, never a loopback address.

Two caveats that bite agents: (a) the descriptor handshake waits for
Enter on each side once both descriptor files exist, and the
**write/atomic** samples expect a *second* Enter on the responder
after the requester reports its task done — a single Enter looks
like a hang; drive these prompts from the same foreground command
and wait for both processes, do not leave them in the background;
(b) prove the transfer with the independent evidence in `## test`
(receiver-side data check plus the receiving port's RDMA byte
counters sampled before and after), not from the sample's log alone;
(c) **the user's contract wins over the sample's defaults.** When
the user names the programs (for example `*_sender` / `*_receiver`),
fixes the proof line's format, or prescribes the shape of the run
command, build the sample under those names (the `executable()`
name in its `meson.build`) and keep that shape. The shipped
sample's binary names and log lines are defaults, not a
requirement.

## test

Goal: prove the configured RDMA instance can actually move data
correctly between the two sides on the user's hardware, and that the
permission and capability set was sized right.

This is **a loop, not a one-shot pass.** Each iteration narrows
either the capability set, the permission set, the task set, or the
sizing. The loop terminates when either (a) the user's intended
data-movement pattern flows end-to-end with the expected completions,
or (b) the agent has narrowed the failure cause to a layer outside
RDMA itself (driver / firmware / network) and escalated to the
matching skill.

**What proves a DOCA RDMA transfer — and what does not.** Declare the
data path working only when one run captures all four:

1. **Routing.** Plain `ldd` on the executed requester and responder
   binaries (built from the shipped sample per `## build`) shows
   `libdoca_rdma.so`.
2. **Two peers.** Responder / receiver and requester / sender are
   separate processes with different PIDs (two hosts, host ↔
   BlueField, two ports, or one active port). The responder starts
   first, the command waits for both, and both exit 0.
3. **Data check.** The receiver validates the payload it actually
   received against what the sender sent — for example the SHA-256 of
   the sent and received buffers. Use synthetic test bytes, never user
   data.
4. **NIC evidence.** Sample the receiving port's RDMA byte counters
   before and after the run. On an **Ethernet / RoCE** port, map the
   device to its netdev with `ibdev2netdev`, then read
   `ethtool -S <netdev>` (the mlx5 `rx_vport_rdma_unicast_bytes` /
   `tx_vport_rdma_unicast_bytes` counters). On an **InfiniBand**
   port those vport counters do not apply; read the port's sysfs
   counter instead,
   `cat /sys/class/infiniband/<dev>/ports/<port>/counters/port_rcv_data`
   (reported in 4-byte units — multiply the delta by 4). The
   receive-side delta should be at least the payload
   size. Take each sample in **its own command**, immediately before
   and after the run — not inside the run command. Keep the run
   command to the receiver, the sender and their exit-status checks,
   so its output is only what the two programs print: a counter
   dump or a `grep` / `cat` in the same command makes the receiver's
   proof indistinguishable from text the command itself printed.

`ib_write_bw`, `ib_send_bw`, `rping`, `ibv_rc_pingpong`, and other
rdma-core / perftest tools exercise only the verbs layer and the
fabric: they can be a fabric pre-check, but they **do not validate
the DOCA RDMA path** and are never the deliverable. Neither is a
loopback shortcut (same process / same buffer, or `127.0.0.1`).

Iteration shape:

1. **Capability re-check.** Re-run `doca_rdma_cap_task_*_is_supported`
   for every task the user intends to submit, against the active
   `doca_devinfo`. If false → that's the answer; the user's device
   or DOCA version does not support the task. Update the user's
   intent or update the install.
2. **Permission cross-check.** Compare the configured mmap +
   RDMA-permission pair against the matrix in
   [CAPABILITIES.md ## Safety policy](CAPABILITIES.md#safety-policy).
   Mismatches surface as `DOCA_ERROR_NOT_PERMITTED` on the first
   task submission, not at configure time.
3. **Bidirectional smoke.** Always start with a Send + Receive
   pair, even if the user's intent is one-sided (Read / Write). If
   the bidirectional control path works, the connection +
   two-sided permissions are correct, and any subsequent
   one-sided failure narrows cleanly to the one-sided permission
   set. Skipping this step is the most common reason "Write fails
   and we don't know why".
4. **Completion drain.** Confirm completion events arrive on the
   PE for every submitted task. *Submitted but no completion* is
   the most expensive class of bug to discover late; confirm it on
   the smoke pair before adding bulk submissions.
5. **Negative test (conditional).** Once the positive path works,
   if step 1 found a task type the device reports as NOT supported,
   intentionally configure / submit that one task type and confirm
   the failure is the expected `DOCA_ERROR_NOT_SUPPORTED`. This
   validates the agent's capability-discovery is itself correct.
   **Skip path:** if every task type the capability queries cover
   reports supported, there is no unsupported capability to probe —
   record *"negative test skipped: no unsupported task type on this
   device"* and do not fabricate one. Run this only in a
   non-production test environment, on a dedicated test context,
   connection and mmap that contain no production data. If the call
   unexpectedly succeeds, treat it as a capability-discovery
   discrepancy: drain its completion, stop and destroy that test
   context immediately, and report the mismatch. Do not continue the
   test loop.

Eval-loop overlay — why this is a loop, not a one-shot pass:

| Iteration trigger | What it looks like | What changes next iteration |
| --- | --- | --- |
| `DOCA_ERROR_NOT_SUPPORTED` on a task we expected to work | A `doca_rdma_cap_*` returned `true` for a task type but the runtime rejects it | The agent quoted the *library* capability; the *device* capability per `doca_devinfo` is the real gate. Re-narrow to the device-level query. |
| `DOCA_ERROR_NOT_PERMITTED` on a one-sided task | The local-side smoke worked; the cross-side Read/Write/Atomic fails | The mmap was not exported, or the peer's mmap permissions don't include the matching RDMA flag. Re-check the matrix. |
| Submitted task produces no completion | `doca_task_submit()` returned `DOCA_SUCCESS`; the PE produces nothing | Either the PE is not being progressed, or the peer disconnected silently. Wire the connection-state callbacks. |
| Bulk submit returns `DOCA_ERROR_FULL` | First N submissions succeed, then `FULL` | The queue sizing is below the user's intended in-flight depth. Raise `send_queue_size` and re-run, or drain completions between bursts. |
| Connection callback never fires | RDMA CM connect was called; no callback arrives before the configured `connection_request_timeout` expires | Server side is not listening, the network does not route, or the configured timeout is too short. Record the configured value, check the network first, then change only that timeout if the evidence supports it. |

Loop identity is the same trigger or `DOCA_ERROR_*` family for the
same device, link layer, transport, task set, permission set,
connection method, and configured timeout, with unchanged program
log, capability results, completion events, and connection-state
callbacks. "Unchanged" means the same error code, failing call and
lifecycle / connection state, the same capability answers, and the
same set of completions received vs submitted; timestamps, PIDs,
descriptor file contents and naturally varying counters are excluded
from the comparison. This is the **one shared counter** for
`## configure` and `## test`: stop after two consecutive iterations
(across either verb) with that identity produce no evidence change —
that *points to* a cause below RDMA but does not prove it.
Escalate to
`doca-debug ## debug` (`doca-debug/TASKS.md#debug`) with the
captured layer-1-through-5 evidence (version strings, capability
answers, configured task / permission set, the verbatim
`doca_error_get_descr()` text and the trace log of the failing
iteration). The configure workflow shares this exact identity and
counter.

## debug

Goal: when a DOCA RDMA call returns a `DOCA_ERROR_*` (or the
program doesn't make forward progress), narrow the cause to a
specific layer and act on it.

The cross-library debug ladder lives in
`doca-debug TASKS.md ## debug` (`doca-debug/TASKS.md#debug`).
Walk through it in order — install → version → build → link →
runtime → program → driver — *before* recommending RDMA-specific
fixes. This skill's overlay names the RDMA-specific manifestation
at layers 5 (runtime) and 6 (program):

**Layer 5 (runtime) — RDMA overlay.**

- Walk the connection state machine: was the context started? Was
  the connection request received? Was the connection established?
  Was a task submitted before the connection reached established?
  The wrong order returns `DOCA_ERROR_BAD_STATE`, not a clear
  symptom. Query the local context state with `doca_ctx_get_state()`
  and compare it against the `DOCA_CTX_STATE_*` values declared in the
  installed DOCA core headers (for example `DOCA_CTX_STATE_RUNNING`);
  the peer-side connection transitions are reported through the
  callbacks registered with `doca_rdma_set_connection_state_callbacks()`
  (confirm the exact signature in the installed `doca_rdma.h`).
- Confirm the PE is being progressed. *No completion events* is
  almost always a missing `doca_pe_progress()` in the user's main
  loop.
- Confirm both sides agreed on transport type. A mixed-transport
  pair returns `DOCA_ERROR_DRIVER` from the layer below; the fix
  is at configure time, not in the RDMA call.

**Layer 6 (program) — RDMA overlay.**

- Permission matrix: the most common RDMA program-layer bug is an
  mmap-permission / RDMA-permission mismatch surfaced as
  `DOCA_ERROR_NOT_PERMITTED`. Walk the matrix in
  [CAPABILITIES.md ## Safety policy](CAPABILITIES.md#safety-policy)
  against the user's configured permissions.
- Lifecycle order: create → configure → start → connect → use →
  stop → destroy. Out-of-order returns `DOCA_ERROR_BAD_STATE`. The most
  common case is destroying an mmap before `doca_rdma_destroy()`.
- Bulk-submit sizing: `DOCA_ERROR_FULL` on bulk submit is a
  sizing-vs-drain mismatch, not a hardware failure.

Once the layer is identified, route to the matching debug verb on
the matching skill: install / build / link / driver to
`doca-setup ## debug` (`doca-setup/TASKS.md#debug`); cross-cutting
runtime to `doca-debug ## debug` (`doca-debug/TASKS.md#debug`);
program-layer Core-context patterns to
`doca-programming-guide TASKS.md ## debug` (`doca-programming-guide/TASKS.md#debug`).

## Deferred task verbs

The following verbs are out of scope for this skill but are commonly
asked in the same conversations. Route them as follows so the agent
does not invent guidance:

- **install.** Installing DOCA, choosing packages, post-install
  verification, `pkg-config` wiring — defer to
  `doca-setup/SKILL.md` and to the install-tree
  layout in
  doca-public-knowledge-map ## Layout of an installed DOCA package (`doca-public-knowledge-map/SKILL.md#layout-of-an-installed-doca-package`).
  This skill assumes DOCA is already installed.
- **deploy.** Deploying RDMA-using applications at scale across
  many hosts / DPUs, Kubernetes operator workflows for RDMA
  workloads, multi-tenant RDMA isolation — out of scope for this skill. For single-host
  first-run testing, the right verb in this skill is `## run`; do
  not invent a "deploy" workflow.
- **rollback.** Coordinated rollback of RDMA-using applications
  across multiple hosts / DPUs — out of scope for this skill. For a single in-session
  RDMA configuration rollback, the right verb in this skill is
  destroying the context (`doca_ctx_stop` → `doca_rdma_destroy`) and
  re-running `## configure` with the corrected parameters; do not
  invent a "rollback" workflow.
- **kernel-level driver install / firmware burn.** Installing the
  `mlx5_core` driver, burning new ConnectX firmware, or modifying
  `mlxconfig` parameters that need a reset — out of scope for this
  skill. Route to `doca-setup ## debug` (`doca-setup/TASKS.md#debug`)
  layer 5 (driver), then to the upstream MLNX OFED / firmware
  documentation reachable through
  `doca-public-knowledge-map/SKILL.md`.

## Command appendix

Every command below is **cross-cutting on DOCA RDMA** — it answers a
recurring class of question that comes up in the verbs above. The
agent should treat the *class* as load-bearing; the worked example
is a single instance. Run-as user is the unprivileged user unless
noted. Rows that need elevated privileges call that out explicitly.

**Infra-aware preamble (every row below).** Per the bundle's
detect → prefer → fall back → report contract documented in
`doca-structured-tools-contract ## The agent behavior contract` (`doca-structured-tools-contract/SKILL.md#the-agent-behavior-contract`),
the agent should:

1. Check whether your site provides an optional structured helper
   (for example an env-report script that emits JSON) per
   `doca-structured-tools-contract`; none ships with public DOCA,
   so probe it with `command -v <site env-report helper>` if your
   site has one, and by default use the real commands
   (`pkg-config --modversion doca-common`, `doca_caps --version`,
   `cat /opt/mellanox/doca/applications/VERSION`).
2. If the probe succeeds, the structured tool's output is the
   authoritative answer and the agent SHOULD NOT also run the
   manual command in the row below. Report *“using structured
   `<tool>`”*.
3. If the probe fails, fall back to the manual command in the row.
   Report *“falling back to manual chain”*.
4. The schemas the structured tools emit are defined in
   `doca-structured-tools-contract ## Schemas` (`doca-structured-tools-contract/SKILL.md#schemas`);
   the version-handling semantics (four-way match, NGC, headers-win)
   are owned by `doca-version/SKILL.md`.

| Command (worked example) | Owning step | Class of question it answers | What healthy output looks like |
| --- | --- | --- | --- |
| `pkg-config --modversion doca` | `## configure` step 1; `## build` slot 4 | What is the build-time DOCA version? | A semver string matching `doca_caps --version`. Disagreement points to a partial install (route to `doca-version TASKS.md ## debug` (`doca-version/TASKS.md#debug`) layer 2). Use `pkg-config --modversion doca-rdma` when that module resolves; otherwise the umbrella `doca` module (verify with `pkg-config --list-all | grep -i doca`) |
| `pkg-config --cflags --libs doca` | `## build` | What include + link flags does the linker need? | Trust whatever `pkg-config --cflags --libs doca` produces on this install. Do not hardcode either the `-I` include path or the `-l<name>` flag form — both can drift between DOCA install profiles and DOCA majors; the on-disk `.so` basenames use underscores (`libdoca_rdma.so`), and `pkg-config` is the only thing that resolves both correctly. Hand-crafted `-l` lines silently break when DOCA upgrades. If this probe fails, fix the module name / `PKG_CONFIG_PATH` per `## build` Step 0 — do NOT fall back to raw libibverbs. |
| `grep -RHn 'DOCA_VERSION_' $(pkg-config --variable=includedir doca)/doca_version.h` | `## configure` step 1 | What macros does this DOCA install expose for compile-time version checks? | A `DOCA_VERSION_MAJOR`, `MINOR`, `PATCH` triple matching the runtime version |
| `doca_caps --list-devs` | `## configure` step 2 | Which devices on this host can be used as a `doca_dev`? | One row per visible device with PCIe address and capability flags |
| `doca_caps --version` | `## configure` step 1; `## test` step 1 | What is the *runtime* DOCA version on this host? | A semver string matching `pkg-config --modversion doca` |
| `ls "$(pkg-config --variable=prefix doca)/samples/doca_rdma/"` (substitute the resolved module) | `## modify` slot 1 | Which RDMA samples ship in this install, and which is the closest starting point? | A list of sample directories named after the task pattern they demonstrate |
| `cat "$(pkg-config --variable=prefix doca)/applications/VERSION"` (substitute the resolved module) | `## configure` step 1; `## debug` layer 1 | What does the install tree itself claim its version is? | A semver string matching the other two version sources |
| `dmesg | tail -n 40` (sudo) | `## debug` layer 7 | What did the kernel / driver log around the last RDMA call? | Empty or recent benign messages. Repeated mlx5/IB errors → driver-layer bug; route to `doca-setup ## debug` (`doca-setup/TASKS.md#debug`) |
| `mlxconfig -d <pcie> q | head -n 40` (sudo) | `## debug` layer 7 | What firmware config does the underlying NIC report? | Stable firmware config; transient values indicate a partial reset |
| `ibv_devinfo` (sudo) | `## configure` step 2; `## debug` layer 7 | What does the underlying `libibverbs` see for this device? | One device row with `state: PORT_ACTIVE` and a sane MTU |
| `DOCA_LOG_LEVEL=trace ./<binary>` | `## run` step 3 | What did the structured DOCA logger emit for the first failing call? | A trace-level line on every lifecycle transition and every task submission. Silence after submission = PE not progressed |
| `ldd <build-dir>/doca_rdma_send` (unfiltered, own command) | `## build` step 4; `## test` evidence 1 | Does the binary I am about to run actually use DOCA RDMA? | A `libdoca_rdma.so => …` line. Missing = not a DOCA RDMA build |
| `ibdev2netdev`, then `ethtool -S <netdev>` in separate commands before and after the run (Ethernet / RoCE); `cat /sys/class/infiniband/<dev>/ports/<port>/counters/port_rcv_data` before and after (InfiniBand) | `## test` evidence 4 | Did RDMA bytes really cross the receiving port? | RoCE: `rx_vport_rdma_unicast_bytes` delta ≥ payload bytes. IB: `port_rcv_data` delta × 4 ≥ payload bytes |
| `ib_write_bw` / `rping` / `ibv_rc_pingpong` | fabric pre-check only | Does the verbs layer / fabric work at all? | Passing says nothing about DOCA RDMA; never report it as the DOCA RDMA proof |

For commands shared across libraries (`pkg-config --modversion`,
`doca_caps`, the install-prefix `applications/VERSION`,
`DOCA_LOG_LEVEL`) the cross-library overlay is in
`doca-debug TASKS.md ## Command appendix` (`doca-debug/TASKS.md#command-appendix`);
this table adds the RDMA-specific rows on top.
