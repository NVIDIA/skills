# DOCA upgrade workflows

**Where to start:** The verbs run `configure → build → modify → run
→ test → debug`. After `## modify` changes source, rerun `## build` before `## run`. The load-bearing flow is `configure` (detect +
report the gap), then `run` (the confirmation-gated guided upgrade),
then `test` (prove it landed), with `debug` for a move that went
wrong. `build` and `modify` are routing stubs — the version-pin
change that selects a target release is owned by other skills.

Read this file when the loader sent you here from
[SKILL.md](SKILL.md). For the upgrade-mode taxonomy, the never-auto
rule, the sunset concern, the error taxonomy, observability, and the
safety overlay, see [CAPABILITIES.md](CAPABILITIES.md). The
version-detection chain is owned by
`doca-version/SKILL.md`; the hardware / firmware /
reboot discipline is owned by
`doca-hardware-safety/SKILL.md`.

Each verb below describes the **shape of the workflow**, not a
copy-paste recipe. The agent's job is to walk the user through the
steps in order, verifying preconditions before recommending the
next call — and, above all, to STOP and ask before any upgrade
command runs.

## configure

> **Prerequisite:** read [CAPABILITIES.md ## Capabilities and modes](CAPABILITIES.md#capabilities-and-modes) and [## Version compatibility](CAPABILITIES.md#version-compatibility) before walking this verb.

Goal: detect what DOCA is installed, discover what newer release is
available, run the apt-source consistency precheck, and report the
gap — all WITHOUT issuing any upgrade.

Steps the agent should walk the user through:

1. **Confirm this is an upgrade, not a first install.** The target
   must have an existing DOCA state that `doca-version` can detect.
   For a container-tag bump the existing state is the running
   image tag/digest, not a host install. If neither is present, STOP and route to
   `doca-setup/SKILL.md`; do not turn a first install
   into an upgrade workflow.
2. **Detect the installed version.** Route to
   `doca-version ## configure` (`doca-version/TASKS.md#configure`)
   and capture the four-source chain plus the four-way match status.
   This skill consumes that result; it does NOT restate the
   detection chain. Record the version and host kind for the session.
3. **Discover the available target release.** Look up what release
   is current via the DOCA Release Notes, reached through
   `doca-public-knowledge-map ## Public documentation entry points` (`doca-public-knowledge-map/SKILL.md#public-documentation-entry-points`).
   Never quote a "latest" version from memory; the target is the one
   the user names or the one the release notes confirm is current.
4. **Run the apt-source consistency precheck.** For any host that
   will receive an `apt`-shaped upgrade, route to
   `doca-version ## apt-source consistency` (`doca-version/TASKS.md#apt-source-consistency`)
   to confirm the configured source channel matches the intended
   target before any move is contemplated.
5. **Validate that the jump is supported.** Check the requested
   `installed → target` path against the public Compatibility Policy
   and target release notes. If that exact jump is not documented,
   fail closed: report it as unsupported and do not invent an
   intermediate-release sequence.
6. **Check for sunset / deprecation status.** Per
   [CAPABILITIES.md ## Capabilities and modes](CAPABILITIES.md#capabilities-and-modes),
   surface whether an installed component appears to be on a
   deprecation track and route the user to the release notes via
   `doca-public-knowledge-map/SKILL.md`
   to confirm, rather than recommending continued investment.
7. **Report the gap.** State the installed release, the target
   release, the upgrade mode (per the mode table), and what moving
   costs. Then STOP — the actual move is gated on explicit
   confirmation in [`## run`](#run).

If detection fails (a `pkg-config` not-found or a four-way mismatch),
this is failed/partial-state diagnosis, not planned-upgrade loading.
Route directly through
`doca-version ## debug` (`doca-version/TASKS.md#debug`), then enter
this file's [`## debug`](#debug) ladder; do not produce a target gap
or confirmation prompt from an incoherent baseline.

## build

> **Routing stub.** An upgrade
> does not produce a build artifact; there is no compile-time output
> of moving a host from one DOCA release to the next. The build
> pattern a DOCA consumer rebuilds against AFTER an upgrade is owned
> by `doca-programming-guide ## build` (`doca-programming-guide/TASKS.md#build`),
> and the build-time-vs-runtime version match is owned by
> `doca-version ## build` (`doca-version/TASKS.md#build`).
>
> This skill's only build-side concern is to SURFACE that an upgrade
> that moves the runtime release may require the user to rebuild
> their application against the new headers — the rebuild itself is
> routed to the two skills above, and the post-upgrade build/runtime
> match is verified in [`## test`](#test). The agent does not invent
> build flags or a rebuild recipe here.

## modify

> **Routing stub.** The concrete
> "modify" an upgrade entails is changing the version pin that
> selects the target release — the apt-source channel pin, or a
> build-manifest minimum, or a container tag. Those edits are owned
> by other skills and this skill does NOT redefine them:
>
> - The apt-source channel pin and the local-repo / network-URL
>   shapes are owned by
>   `doca-version ## apt-source consistency` (`doca-version/TASKS.md#apt-source-consistency`)
>   and the install path in
>   `doca-setup ## configure` (`doca-setup/TASKS.md#configure`).
> - A build-manifest `pkg-config` minimum or a container-tag pin is
>   owned by `doca-version ## modify` (`doca-version/TASKS.md#modify`).
>
> This skill's role is to name *which* pin a chosen upgrade target
> requires changing and to route the edit to the owning skill; the
> agent does not invent a channel URL, a version literal, or a tag
> string here.

## run

> **Prerequisite:** read [CAPABILITIES.md ## Capabilities and modes](CAPABILITIES.md#capabilities-and-modes) and [## Safety policy](CAPABILITIES.md#safety-policy) before walking this verb.

Goal: walk the guided upgrade — but ONLY after the gap has been
reported in [`## configure`](#configure) AND the user has explicitly
confirmed. This verb is where the never-auto rule is enforced.

Steps the agent should walk the user through (in order):

1. **Confirm before acting.** Restate the `installed → target` gap
   and the upgrade mode, then obtain explicit user confirmation per
   [CAPABILITIES.md ## Safety policy](CAPABILITIES.md#safety-policy).
   No upgrade command runs until the user says yes; *"should I
   upgrade?"* is answered with the gap and a request to confirm. If
   the user declines or does not explicitly confirm, state that no
   upgrade will proceed, summarize the captured current state, and
   stop awaiting further instructions.
2. **Confirm a rollback path first.** Before the move, confirm the
   prior version anchors are captured and a rollback exists for the
   chosen mode (reinstall the captured prior package set, reflash the
   prior BFB, redeploy the prior base image / container tag, then
   re-verify the four-way match against the captured baseline) per the
   rollback-first rule.
   Apply the viability criteria in
   [CAPABILITIES.md ## Safety policy](CAPABILITIES.md#safety-policy);
   record the immutable rollback artifact and its verification
   command, and STOP if it cannot be resolved or restored.
3. **Open a maintenance window when the move is disruptive.** For a
   host carrying real workload, any shared-service disruption, BFB
   reflash, or reboot-class step, require the explicit time-boxed
   window from the safety policy. Record the start/end time, affected
   workloads, notified stakeholders, OOB contact, and rollback owner;
   if that gate is incomplete, STOP before applying the move. For an
   idle dedicated non-prod target, record the isolation evidence and
   proceed without inventing a stakeholder window.
4. **Apply the mode-appropriate move.** For a host apt upgrade,
   route the package-set convergence to
   `doca-setup ## configure` (`doca-setup/TASKS.md#configure`)
   after the apt source is reconciled. The agent does not invent the
   package list; it uses the documented install procedure.
5. **Delegate every hardware / firmware / reboot step.** A BFB
   reflash, a BlueField mode flip, an `mlxconfig` write, or any cold
   power cycle the target release requires is routed to
   `doca-hardware-safety ## modify` (`doca-hardware-safety/TASKS.md#modify`)
   and the pre-flight discipline in
   `doca-hardware-safety ## configure` (`doca-hardware-safety/TASKS.md#configure`).
   This skill names *when* such a step is part of the upgrade; that
   skill names *how* it is applied safely. The agent never redefines
   the reflash / mode-flip / power-cycle steps here.
6. **Gate the workload behind verification.** Do not declare the
   upgrade done until [`## test`](#test) passes; route the
   post-change workload gate through
   `doca-hardware-safety ## run` (`doca-hardware-safety/TASKS.md#run`)
   when the move touched hardware state.

## test

> **Prerequisite:** read [CAPABILITIES.md ## Observability](CAPABILITIES.md#observability) before walking this verb.

Goal: prove the upgrade landed — the install converged on the target
release and is internally consistent — before any workload depends
on it.

**Target for a rollback / downgrade.** For a rollback, the *target*
is the historical known-good release the user names (from the
pre-upgrade record or change log), not the pre-move snapshot that
[`## configure`](#configure) took of the current, already-upgraded
install; if no known-good release is recorded, ask before acting.
Success means every source matches that known-good release (normalized per
`doca-version CAPABILITIES.md ## Version compatibility`), the BFB /
container tag equals the recorded rollback artifact, and the workload
that motivated the rollback passes the same check that failed before
(or the `doca-hardware-safety ## run` workload gate when hardware state
was touched).

This is **a loop, not a one-shot pass.** Each iteration re-reads the
version state and compares against the target; the loop terminates
when the four-way match holds on the target release (or the
accepted supported BFB pairing of step 1), or after at most
two corrective iterations (then exit to [`## debug`](#debug) step 4
with all captures).

Iteration shape:

1. **Post-upgrade four-way match.** Route to
   `doca-version ## test` (`doca-version/TASKS.md#test`) and
   confirm `pkg-config --modversion doca-common`,
   `cat /opt/mellanox/doca/applications/VERSION`, `doca_caps
   --version`, and (on BlueField) the BFB version all agree on the
   *target* release. A partial result is a failed upgrade — except a
   BFB that the plan deliberately left on an older release. Decision
   branch for an older BFB:
   - **Accept** only when the Compatibility Policy lists that exact
     host/BFB pair as supported AND the user accepted that pairing in
     the [`## configure`](#configure) gap report; record it as the
     accepted pairing (not four-way coherent, but supported).
   - **Otherwise** treat it as the host/BFB-skew failure and route to
     [`## debug`](#debug).
2. **Compare against the captured baseline.** Per
   [CAPABILITIES.md ## Observability](CAPABILITIES.md#observability),
   the pre-upgrade state was captured in [`## configure`](#configure);
   the post-upgrade state must show the target release, not the old
   one, on every source except an accepted BFB pairing from step 1.
3. **Confirm host/BFB are in step.** On BlueField hosts, confirm the
   BFB moved with the host packages (or is the accepted supported
   pairing from step 1); an unplanned skew is the host/BFB row in
   [CAPABILITIES.md ## Error taxonomy](CAPABILITIES.md#error-taxonomy)
   and routes back to [`## debug`](#debug).
4. **Confirm the consumer still builds / runs.** If the user has an
   application, confirm it builds and runs against the new release
   per `doca-version ## test` (`doca-version/TASKS.md#test`); a
   build/runtime skew after the move is a failed upgrade.
5. **Loop back if any source still reads the old release.** Re-run
   from step 1 after a corrective action from [`## debug`](#debug),
   at most twice. If a source still reads the old release after the
   second corrective iteration, stop looping and apply
   [`## debug`](#debug) step 4 (rollback / escalate).

## debug

> **Prerequisite:** read [CAPABILITIES.md ## Error taxonomy](CAPABILITIES.md#error-taxonomy) before walking this verb.

Goal: when an upgrade fails or lands partially, diagnose it before
any other layer is considered. The upgrade-level failure modes are
enumerated in
[CAPABILITIES.md ## Error taxonomy](CAPABILITIES.md#error-taxonomy);
this verb is the recovery ladder.

**The recovery ladder.**

1. **Read all four sources.** Route to
   `doca-version ## debug` (`doca-version/TASKS.md#debug`) and
   capture the post-upgrade four-source state. Identify which sources
   moved to the target and which did not.
2. **Classify the failure.** Map the captured state to a row in
   [CAPABILITIES.md ## Error taxonomy](CAPABILITIES.md#error-taxonomy):
   - **Apt-source drift** → reconcile the source first per
     `doca-version ## apt-source consistency` (`doca-version/TASKS.md#apt-source-consistency`),
     then re-converge. The recovery target for an accidental drift is
     the captured pre-drift baseline by default. Moving forward to the
     drifted release instead is a planned move: it needs the
     `## configure` gap report and explicit confirmation in
     [`## run`](#run). If no pre-drift baseline was captured, ask the
     operator which release the host should be on before converging.
   - **Aborted transaction / `dpkg` interrupted** → recover the
     package database first: in the same reply give the user the
     commands to run (they change package state) — `sudo dpkg
     --configure -a`, then `sudo apt-get -f install` (Debian/Ubuntu).
     The agent does not run them itself; do not re-run the upgrade as the first action, and
     re-detect via `doca-version` afterwards. If either command
     exits non-zero, do not repeat it or force-remove packages;
     capture its full error output (redact credentials and repo
     tokens), and route to `doca-setup ## debug`
     (`doca-setup/TASKS.md#debug`). If the package database still
     cannot be repaired, treat the host as having no package-level
     rollback and escalate to the operator's platform owner.
   - **Partial upgrade** → after explicit confirmation and a
     confirmed rollback path, converge the package set on one release
     via the install path in
     `doca-setup ## debug` (`doca-setup/TASKS.md#debug`).
   - **Host/BFB skew** → the BFB did not move with the host packages;
     the corrective action is bringing the BFB to the matching release,
     routed to `doca-hardware-safety ## modify`
     (`doca-hardware-safety/TASKS.md#modify`), which owns the reflash
     gates.
3. **Re-verify against the target.** After the corrective action,
   re-run [`## test`](#test) step 1; the four-way match (or accepted
   BFB pairing) must hold on the target release before any other layer is reconsidered.
4. **Bound identical failures.** If the exact same four-source state
   and error recur after one documented corrective action, stop
   repeating it. *Same* means the normalized four source strings (or
   *absent*), the installed `doca-*` package versions, the configured
   apt channel, and the error text with timestamps / PIDs removed are
   identical. Preserve both identical captures, invoke the
   rollback/escalation path, and do not recommend an unbounded retry.
5. **Hand off a residual software-layer symptom.** Once the version
   state is known-good and a symptom remains, route to
   `doca-debug ## debug` (`doca-debug/TASKS.md#debug`) with the
   captured upgrade state as evidence.

When the failure is a hardware-state failure that has no documented
recovery (a one-way firmware roll, a bricked BFB), the agent applies
the refuse-and-escalate rule owned by
`doca-hardware-safety ## debug` (`doca-hardware-safety/TASKS.md#debug`)
— it does not guess at a recovery.

## Deferred task verbs

The following verbs are out of scope for this skill but are commonly
asked in the same conversations. Route them as follows so the agent
does not invent guidance:

- **install / first-time setup.** Owned by
  `doca-setup ## recognize` (`doca-setup/TASKS.md#recognize`) and
  `doca-setup ## no-install` (`doca-setup/TASKS.md#no-install`).
  This skill assumes something is already installed; an upgrade is
  *moving from one installed release to another*.
- **version detection in isolation.** Owned by
  `doca-version ## configure` (`doca-version/TASKS.md#configure`).
  This skill consumes the detected version; it does not own the
  detection chain.
- **the hardware / firmware / reboot step itself.** Owned by
  `doca-hardware-safety ## modify` (`doca-hardware-safety/TASKS.md#modify`).
  This skill names when a reflash / mode-flip / cold-power-cycle is
  part of an upgrade; that skill owns how it is applied safely.
