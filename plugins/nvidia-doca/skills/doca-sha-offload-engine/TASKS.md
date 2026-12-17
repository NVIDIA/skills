# DOCA SHA Offload Engine — Tasks

**Where to start:** The verbs that carry real workflow
content are `## configure`, `## build`, `## run`,
`## test`, `## debug`, and `## use`. The other verbs
(`install`, `modify`) carry preconditions and a
refuses-to-patch routing stub.

This file is loaded by [`SKILL.md`](SKILL.md) after
[`CAPABILITIES.md`](CAPABILITIES.md). It walks the agent
through the task verbs every artifact in this bundle
exposes (`install / configure / build / modify / run /
test / debug / use`), then defers task verbs that do not
belong here.

## install

Goal: confirm the host has every precondition the engine's
build + load + run sequence needs **before** any
engine-specific work begins.

This skill does **not** own DOCA installation; that path
lives in `doca-setup/SKILL.md`. The
`doca-sha-offload-engine`-specific preconditions:

1. **`doca-sha.pc` is present.** Run
   `pkg-config --modversion doca-sha`. If the `.pc` does
   not resolve, the installed DOCA does not include
   doca-sha; route to
   `../../libs/doca-sha/SKILL.md` (`doca-sha/SKILL.md`)
   and `doca-setup/SKILL.md`.
2. **OpenSSL ≥ 1.1.1 is present** per the shipped
   `engine_readme.md`. Verify via `openssl version`. OpenSSL
   3.x is supported via the legacy ENGINE code path
   per
   [`CAPABILITIES.md ## Version compatibility`](CAPABILITIES.md#version-compatibility).
3. **The `doca-sha-offload-engine` package is
   installed**, so `libdoca_sha_offload_engine.so` and
   `engine_readme.md` are present under
   `${DOCA_DIR}/tools/doca_sha_offload_engine/`. For
   applications that call the ENGINE API, the OpenSSL
   development headers are also needed (`libssl-dev` on
   Ubuntu, `openssl-devel` on RHEL).
4. **DOCA SHA device is visible to DOCA.**
   `doca_caps --list-devs` (per
   `../doca-caps/TASKS.md#run` (`doca-caps/TASKS.md#run`))
   reports a device whose PCIe address the operator
   plans to bind via `set_pci_addr`. The default PCIe
   address in the shipped `engine_readme.md` is `03:00.0`; the
   operator must confirm this matches their hardware
   before relying on it.
5. **The application embedding the engine has access to
   OpenSSL's ENGINE API.** For programmatic embedding,
   the app must link against `libcrypto`; for CLI
   embedding the `openssl` binary on the host is enough.

If any precondition fails, stop and route; engine-layer
diagnosis against a missing OpenSSL, a missing
`libssl-dev`, or an absent doca-sha install wastes time.

## configure

Goal: pick the PCIe address of the DOCA SHA device, the
load pattern (CLI vs programmatic), and the OpenSSL
algorithm coverage the deployment needs.

Steps the agent walks the user through, in order:

1. **Confirm the engine is the right surface.** Walk
   [`CAPABILITIES.md ## Capabilities and modes`](CAPABILITIES.md#capabilities-and-modes)
   engine-vs-library selection table. If the user is
   writing a new pipeline, route to
   `../../libs/doca-sha/SKILL.md` (`doca-sha/SKILL.md`);
   if the user needs SHA-224 or another non-covered
   algorithm, the engine is the wrong answer.
2. **Identify the DOCA SHA PCIe address (mandatory).**
   Run `doca_caps --list-devs` and confirm the target
   device's PCIe address matches the device the workload
   is intended to bind before proceeding; on a multi-device
   or multi-tenant host, do not rely on the default. The
   `03:00.0` default is a hint only: use it without
   override only when the confirmed address is `03:00.0`;
   otherwise the operator passes the PCIe address at load
   time via the `set_pci_addr` ctrl-cmd.
   The ctrl-cmd applies only to the process that loads the
   engine: for CLI use, either pass it on every `openssl`
   command or set it once in an `openssl.cnf` engine section
   (see [`CAPABILITIES.md ## Capabilities and modes`](CAPABILITIES.md#capabilities-and-modes)
   *PCIe-address configuration*).
3. **Decide CLI vs programmatic load.** For an `openssl
   dgst` / `openssl speed` driven pipeline, CLI is the
   right answer (no application change). For an
   application calling OpenSSL programmatically, the
   verified `ENGINE_load_dynamic` / `ENGINE_by_id` /
   `ENGINE_ctrl_cmd_string` / `ENGINE_init` /
   `ENGINE_set_default_digests` block from the shipped
   `engine_readme.md` is the minimum source change.
4. **Decide whether to use `-engine_impl`.** Per
   [`CAPABILITIES.md ## Observability`](CAPABILITIES.md#observability),
   `-engine_impl` disables OpenSSL's software fallback.
   In **production** the operator may want fallback
   enabled (the engine fails open to software SHA when
   the device is unavailable); in **verification** the
   operator wants `-engine_impl` (so a missed offload
   surfaces as an error, not a silent software hash).
5. **For `openssl speed` perf characterization, decide
   the `-async_jobs` and `-multi` values.** Per the
   shipped `engine_readme.md`, the engine's perf surface depends on
   the OpenSSL async pipeline; the agent surfaces this
   to the user before they ask for a *“quick benchmark”*
   that would not exercise the engine's actual scaling
   shape.
6. **Confirm the engine path.**
   `ls ${DOCA_DIR}/tools/doca_sha_offload_engine/libdoca_sha_offload_engine.so`.

## build

The engine ships **pre-built** in the `doca-sha-offload-engine`
package; there is nothing to compile:

1. **Install the package** (`doca-sha-offload-engine`) with the
   DOCA install, per `doca-setup/SKILL.md`.
2. **Confirm the `.so` is present.**
   `ls ${DOCA_DIR}/tools/doca_sha_offload_engine/libdoca_sha_offload_engine.so`.
3. **Set the PCIe address at load time** when the DOCA SHA
   device is not at `03:00.0`, via `set_pci_addr`.
4. **Read the shipped `engine_readme.md`** next to the engine
   for the load, digest and `openssl speed` examples.
5. **Confirm transitive dependencies.** Run
   `ldd <engine.so>` and verify the OpenSSL and DOCA
   shared objects all resolve. Missing transitive
   dependencies are the most common cause of layer-1
   load errors per
   [`CAPABILITIES.md ## Error taxonomy`](CAPABILITIES.md#error-taxonomy).

Routing for nearby "build" questions:

- *“I want to build a PROVIDER instead of an ENGINE for
  OpenSSL 3.x.”* → out of scope; the shipped artifact is
  an ENGINE, not a PROVIDER. Route to the OpenSSL
  upstream PROVIDERS migration guide via
  `doca-public-knowledge-map/SKILL.md`.
- *“I want to author my own ENGINE wrapping a different
  doca library.”* → out of scope; route to
  `doca-programming-guide TASKS.md ## build` (`doca-programming-guide/TASKS.md#build`).

## modify

**Do not patch the engine.** It ships pre-built; change
only how it is loaded and invoked.

What the agent *does* modify is the **load + invocation
environment** — the PCIe address (via the `set_pci_addr`
ctrl-cmd), the
`-async_jobs` / `-multi` knobs on `openssl speed`, the
inclusion of `-engine_impl`, the OpenSSL `engines`
configuration in `openssl.cnf` for system-wide loads.
Treat *“modify the invocation, not the engine source”*
as the operating mode.

Routing for nearby "modify" questions:

- *“The engine should support SHA-224 / SHA-384 /
  SHA-3 / HMAC-SHA.”* → out of scope; that would be a
  source-level extension. The user can either (a) use
  doca-sha directly for those algorithms if the library
  supports them per
  `../../libs/doca-sha/CAPABILITIES.md` (`doca-sha/CAPABILITIES.md`),
  or (b) use OpenSSL's software path for the non-covered
  algorithms.
- *“I want to enable the engine's debug logging.”* → the
  engine exposes only the `set_pci_addr` ctrl-cmd; raise
  DOCA logging per `doca-debug/SKILL.md`.
- *“I need the engine to do incremental hashing across
  many `EVP_DigestUpdate` calls.”* → the verified
  engine is one-shot per the shipped `engine_readme.md`. For
  true incremental hashing, route to
  `../../libs/doca-sha/` (`doca-sha/SKILL.md`)
  and the partial-hash task there.

## run

The load + verify flow — every session goes through it.
The detailed OpenSSL surface lives in the upstream
OpenSSL documentation; this section names the *shape* of
the flow, not the verbatim recipe.

> **Do-not-invent guard (openssl flag spellings).** There
> is no `-engine-options`
> flag for `openssl dgst` — **it does not exist** in
> upstream OpenSSL. The bundle’s canonical pattern is two
> commands: first
> `openssl engine dynamic -pre NO_VCHECK:1 -pre SO_PATH:<path> -pre LOAD -vvv -t -c`
> to probe the engine, then `openssl dgst -sha256 -engine <path> -engine_impl`
> to run the digest through it. The bundle’s exact spelling
> is `-engine_impl` with an **underscore** — not `-engine-impl`
> with a hyphen; some OpenSSL builds may accept both, but the
> bundle’s verbatim form is the underscore. The engine ID is
> `doca_sha_offload_engine`; the `.so` is installed at
> `${DOCA_DIR}/tools/doca_sha_offload_engine/libdoca_sha_offload_engine.so`.

1. **Confirm the `.so` and the environment.** Per
   [`## install`](#install), [`## configure`](#configure),
   and [`## build`](#build).
2. **Probe the engine load.** Run the verified
   `openssl engine dynamic -pre NO_VCHECK:1 -pre
   SO_PATH:<path-to-libdoca_sha_offload_engine.so> -pre
   LOAD -vvv -t -c` invocation per the shipped
   `engine_readme.md`. On success the output prints the engine
   name, the `[SHA1, SHA256, SHA512]` available digests,
   and the `set_pci_addr` ctrl-cmd. If the output is
   missing any of those, route to
   [`## debug`](#debug) layer 1 or 2.
3. **Run the SHA-224 negative test first.** Run
   `openssl dgst -sha224 -engine <path> -engine_impl`
   on a known input. The expected output is an error
   (SHA-224 is not in the engine's set), and it proves OpenSSL
   consulted the engine only if step 2's load probe succeeded
   AND the error is the engine's digest rejection
   (`Error setting digest` per the shipped readme, or the
   equivalent digest-rejection / "not supported" wording of
   the installed OpenSSL build) with no engine-load error
   before it. Any other error
   (path not found, `LOAD` failed, missing dependency) means
   the engine never loaded — route to [`## debug`](#debug)
   layer 1 or 2. If the call succeeds anyway, the engine is
   NOT being consulted — route to [`## debug`](#debug) layer 4.
4. **Run a positive test.** Run `openssl dgst -sha256
   -engine <path> -engine_impl` on a known input.
   Expected: a correct SHA-256 hash and a stderr line
   matching `engine "doca_sha_offload_engine" set.` per
   the shipped `engine_readme.md` examples.
5. **For programmatic deployment, drop the verified
   load block into the application** — the single checked copy
   is in [`CAPABILITIES.md`](CAPABILITIES.md) *Engine-load pattern*
   (use the absolute path the `ls` check printed). Check every
   return value as shown there.
   Pair it with the verified unload sequence
   (`ENGINE_unregister_digests` →
   `ENGINE_finish` → `ENGINE_free`). Quote these
   verbatim from the shipped readme; do not invent
   alternative function names.
6. **Plan the perf-comparison run** only after the
   verification is green. Per
   [`## test`](#test) the agent walks an `openssl speed`
   comparison with and without the engine.

When recording the run for downstream consumers, write
down: `pkg-config --modversion doca-sha`,
`openssl version`, host OS / kernel / NUMA, DOCA SHA
device PCIe address, the engine load output (`openssl
engine dynamic -vvv -t -c`), the SHA-224 negative test
result, the positive test result, and the
`-engine_impl` flag's presence / absence.

## test

The engine's `## test` verb covers TWO loops: (a)
verification — *did the engine actually run* — and (b)
performance characterization — *for what message-size
mix is the engine a win*.

### Verification loop

**The SHA-224 negative test is mandatory.** Without it,
the operator cannot tell whether DOCA SHA ran or
whether OpenSSL silently used its software path. Per
[`CAPABILITIES.md ## Observability`](CAPABILITIES.md#observability)
prove-offload pattern:

1. Confirm the engine load probe from [`## run`](#run)
   step 2 succeeded in this session (engine name,
   `[SHA1, SHA256, SHA512]`, `set_pci_addr` printed), then run
   `openssl dgst -sha224 -engine <path>
   -engine_impl <some-input>`. Expected: an engine
   digest-rejection error (`Error setting digest` per the
   shipped readme; other OpenSSL builds may word it
   differently, e.g. "not supported"). Pass only if the load
   probe succeeded AND the failure is that digest rejection;
   do not decide on the string alone; an engine-load error or
   any other failure is a load / register problem — route to
   [`## debug`](#debug) layer 1 or 2. If
   the call succeeds with a hash, OpenSSL is silently
   using software SHA — the engine is not being
   consulted. Route to [`## debug`](#debug) layer 4.
2. Run `openssl dgst -sha256 -engine <path>
   -engine_impl <some-input>`. Expected: a correct
   SHA-256 hash and a stderr line
   `engine "doca_sha_offload_engine" set.`. If this
   fails, route to [`## debug`](#debug) layer 2 or 3.
3. Repeat (2) for `-sha1` and `-sha512`. All three
   should succeed.
4. Only after all four steps pass is the engine
   verified.

### Performance-characterization loop

Per the shipped `engine_readme.md`, `openssl speed` is the
documented surface.
The eval-loop overlay:

| Iteration trigger | What it looks like | What changes next iteration |
| --- | --- | --- |
| `openssl speed -evp sha1 -bytes 10000 -elapsed` without the engine completes; the same command with `--engine` and no `-async_jobs` is slower or about equal | Round-trip cost dominates for small messages without async batching | Add `-async_jobs 256` and re-run; the engine's async surface is what changes the picture. |
| Engine with `-async_jobs 256` wins comfortably; engine without `-async_jobs` does not | Workload's deployment must enable async to benefit | The agent's recommendation is "deploy with async enabled, or move to the doca-sha library directly for finer-grained control of the parallelism shape". |
| Engine wins at 100 KB but not at 10 KB | The crossover point is between those sizes for this platform | Capture the message-size mix the production workload actually uses; if it is dominantly below the crossover, the engine is not a win for that pipeline. |
| Engine wins on synchronous `openssl dgst` for a single large message | The single-call path is doca-sha's natural shape | Quote the result alongside the message size; do NOT extrapolate to a workload with many small messages. |
| Same invocation produces different numbers across two hosts at the same DOCA version | DOCA SHA device, firmware, or NUMA delta below DOCA | Capture the (DOCA + OpenSSL + device + firmware + NUMA) tuple on both hosts; route through `doca-version TASKS.md ## test` (`doca-version/TASKS.md#test`). |
| Same invocation produces different numbers on the same host across DOCA versions | Regression signal | Cross-link both baselines, name the changed fields, route to `doca-version TASKS.md ## debug` (`doca-version/TASKS.md#debug`). |

The agent's rule: every change to the OpenSSL invocation
re-opens the loop. Re-running with `-multi 8` without
re-walking the `-async_jobs` knob first is exactly the
failure mode this loop replaces.

**Loop bound.** Change one knob per iteration (message size,
`-async_jobs`, or `-multi`) and run at most 6 iterations per
session. Stop early when two consecutive iterations change the
engine-vs-CPU ranking for none of the message sizes measured
(an *unchanged picture*: same winner per size; throughput
differences within the run-to-run spread do not count as a
change). To establish that spread, run each command
configuration at least 3 times (5 recommended) and record the
min / max / median; the spread is max − min. Two consecutive
iterations are unchanged when neither the per-size winner nor
the spread changes. Exit with the table of
command lines and results captured so far, per the
baseline-capture rule below. If the engine never wins at any
size measured, report that as the result and walk
[`## use`](#use) step 3; if numbers are unstable between repeats
of the same command, stop and route to `doca-debug/SKILL.md`
with the captured runs.

**Baseline-capture rule.** When the goal is a baseline,
the captured artifact must include `pkg-config
--modversion doca-sha`, `openssl version`, the device
PCIe address, the `openssl speed` command lines (engine
on and engine off), the `-async_jobs` and `-multi`
values, and the host's CPU SHA-NI status (for the CPU
baseline).

## debug

When the engine fails to load, register, or engage,
walk the
[`CAPABILITIES.md ## Error taxonomy`](CAPABILITIES.md#error-taxonomy)
layers in order:

1. **Load-layer.** `openssl engine dynamic -pre LOAD
   -vvv` fails or the verbose output does not list
   the engine. Confirm the `SO_PATH` is the verified
   `${DOCA_DIR}/tools/doca_sha_offload_engine/libdoca_sha_offload_engine.so`;
   run `ldd <engine.so>` to surface missing transitive
   dependencies; confirm OpenSSL on the host matches
   what the engine was built against.
2. **Register-layer.** Engine loaded but the
   `[SHA1, SHA256, SHA512]` digests are not listed, or
   `set_pci_addr` is rejected, or
   `ENGINE_set_default_digests` returns 0. Confirm the
   PCIe address is a valid DOCA SHA device via
   `doca_caps --list-devs`; route to
   `../doca-caps/TASKS.md#run` (`doca-caps/TASKS.md#run`).
3. **Runtime-layer.** Engine registered, but a digest
   call fails. Confirm the message size against
   `doca_sha_cap_get_max_src_buf_size` per
   `../../libs/doca-sha/CAPABILITIES.md` (`doca-sha/CAPABILITIES.md`);
   raise `DOCA_LOG_LEVEL` to surface the engine's
   internal logging.
4. **Engine-not-engaged.** The `openssl dgst` call
   completed and produced a hash, but the SHA-224
   negative test from [`## test`](#test) shows OpenSSL
   silently used the software path. Common causes:
   the engine was loaded but `ENGINE_set_default_digests`
   was not called; the application was started before
   the engine was registered; the OpenSSL `engines`
   config does not actually include the engine. Re-walk
   [`## run`](#run) steps 2 and 3.
5. **Version.** Cross-cutting partial-install /
   mixed-version. Walk
   `doca-version TASKS.md ## debug` (`doca-version/TASKS.md#debug`)
   end-to-end; confirm OpenSSL and the engine were
   built against compatible toolchains.
6. **Cross-cutting.** Layers 1–5 are clean but the
   failure persists, which points to a cause below DOCA
   (driver, firmware, NUMA) without proving it. Hand off to
   `doca-debug TASKS.md ## debug` (`doca-debug/TASKS.md#debug`)
   and
   `doca-setup TASKS.md ## debug` (`doca-setup/TASKS.md#debug`).

Walk each layer once (a fix attempt = one change at that layer,
then re-running that layer's verification probe); after one fix attempt per layer, if the
symptom is unchanged (same OpenSSL error text and same load
output), move on rather than retrying. If all layers are walked
and the failure persists, stop and escalate with the evidence
listed under [`## run`](#run) (versions, device address, load
output, both digest test results).

In every case: **quote what OpenSSL and the engine
reported.** Do not paraphrase the load output; do not
collapse the SHA-224 test into "the engine works".

## use

Goal: turn a verified engine + perf characterization
into an integration decision — *“do I deploy this engine
or rewrite to doca-sha?”*.

The decision shape this skill teaches:

1. **Confirm verification.** The SHA-224 negative test
   from [`## test`](#test) is the gate; an unverified
   engine deployment is a deployment that silently
   falls back to software SHA on a moment's notice.
2. **Quote the win alongside the message-size mix.**
   *“The engine wins at 100 KB with `-async_jobs 256`;
   at 4 KB the CPU wins”* is a defensible deployment
   recommendation; *“the engine is faster”* is not.
3. **For deployments where the workload's message-size
   mix is below the crossover, the right answer is NOT
   the engine.** It may be doca-sha directly with a
   custom batching strategy, or the host's SHA-NI path,
   or a redesign that batches more aggressively before
   hashing.
4. **For deployments where the application code is
   fixed and cannot adopt doca-sha directly,** the
   engine is the right answer even when the win is
   small — the alternative is no offload at all.
5. **Plan the deprecation path on OpenSSL 3.x.** The
   ENGINE API is deprecated in OpenSSL 3.x in favor of
   PROVIDERS; the engine still works via the legacy
   code path per
   [`CAPABILITIES.md ## Version compatibility`](CAPABILITIES.md#version-compatibility),
   but a deployment that wants to be future-proof
   should plan a doca-sha-direct rewrite.
6. **Per-release re-verification.** Every DOCA upgrade
   AND every OpenSSL upgrade requires re-running the
   SHA-224 verification AND the `openssl speed`
   characterization. The agent does not assume a
   known-good deployment survives version bumps without
   re-testing.

## Deferred task verbs

The verbs below are not `doca-sha-offload-engine` work
and should be routed out:

- **install DOCA** ⇒ `doca-setup/TASKS.md`.
- **author a new SHA pipeline against doca-sha
  directly** ⇒
  `../../libs/doca-sha/SKILL.md` (`doca-sha/SKILL.md`).
- **offload algorithms the engine does not cover
  (SHA-224, SHA-3, MD5, HMAC-SHA)** ⇒
  `../../libs/doca-sha/CAPABILITIES.md` (`doca-sha/CAPABILITIES.md`)
  for the library's coverage; for genuine non-coverage,
  route to OpenSSL's software path or to a different
  bundle.
- **OpenSSL PROVIDER authoring (OpenSSL 3.x
  long-term)** ⇒ out of scope; route via
  `doca-public-knowledge-map/SKILL.md`
  to the OpenSSL upstream PROVIDERS migration docs on
  `openssl.org`.
- **hardware-touching changes underneath** (firmware
  burn on the DOCA SHA device, BFB reflash) ⇒
  `doca-hardware-safety/SKILL.md`.
