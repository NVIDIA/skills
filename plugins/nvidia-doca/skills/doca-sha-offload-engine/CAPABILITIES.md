# DOCA SHA Offload Engine — Capabilities

**Where to start:** This file is loaded by [`SKILL.md`](SKILL.md).
It documents *what the engine actually offloads vs falls
back*, *when the engine is the right surface vs the
underlying doca-sha library*, *which OpenSSL + DOCA
combinations it requires*, *the layered error and
observability surfaces*, *the message-size window in
which the engine is a perf win*, and *the safety
overlay*. The pattern overview names the recurring
engine-class questions; pick the pattern first, then
drill into the H2 that owns the substance. For the
*how*, jump to [TASKS.md](TASKS.md).

## Pattern overview

Every `doca-sha-offload-engine`-class question this
skill teaches resolves into one of six patterns.

| Engine pattern | Class shape | Where the substance lives |
| --- | --- | --- |
| 1. Pick engine vs doca-sha directly | Decide *before* writing any code (or before wiring the engine into the deployment) whether the OpenSSL ENGINE wrapper is the right answer or whether the application should call doca-sha directly. The engine is right for existing pipelines wanting offload with no code change; doca-sha is right for new pipelines or for fine-grained control. | [`## Capabilities and modes`](#capabilities-and-modes) engine-vs-library selection table |
| 2. Configure the PCIe address | The engine defaults to PCIe address `03:00.0` (shipped `engine_readme.md` example); on systems where DOCA SHA lives at a different PCIe address, the operator sets the run-time `set_pci_addr` ctrl-cmd. | [`## Capabilities and modes`](#capabilities-and-modes) PCIe-address configuration + [TASKS.md ## configure](TASKS.md#configure) |
| 3. Load and register the engine | The engine is loaded through OpenSSL's standard ENGINE API — either via `openssl engine dynamic -pre LOAD ...` for CLI usage or via `ENGINE_load_dynamic` / `ENGINE_by_id` / `ENGINE_ctrl_cmd_string` / `ENGINE_init` / `ENGINE_set_default_digests` for programmatic usage. The verified load pattern is in the shipped `engine_readme.md`. | [`## Capabilities and modes`](#capabilities-and-modes) engine-load pattern + [TASKS.md ## run](TASKS.md#run) |
| 4. Prove offload actually engaged | A successful `openssl dgst` does NOT prove the engine ran — OpenSSL falls back to software SHA when the engine is missing or fails to register. The *“SHA-224 negative test”* + the `-engine_impl` flag are the verified proofs that the engine was actually called. | [`## Observability`](#observability) prove-offload pattern + [TASKS.md ## test](TASKS.md#test) |
| 5. Characterize the message-size win | The engine offload adds round-trip cost to each digest; for small messages CPU SHA usually wins, and for large messages (especially with `-async_jobs`) the engine is expected to win — but that is a hypothesis to measure on the user's platform, not a result to quote. The crossover point is workload- and platform-specific. | [`## Capabilities and modes`](#capabilities-and-modes) message-size-window rule + [TASKS.md ## test](TASKS.md#test) |
| 6. Diagnose a load / digest failure | Walk the layered error taxonomy — load-layer (engine `.so` not found, OpenSSL version mismatch) / register-layer (engine loaded but digests not registered, PCIe address rejected) / runtime-layer (engine engaged but a specific digest call failed) / version / cross-cutting (driver, firmware, NUMA). | [`## Error taxonomy`](#error-taxonomy) + [TASKS.md ## debug](TASKS.md#debug) |

Two cross-cutting rules that apply to *every* pattern
above:

- **A successful invocation does not prove offload.**
  Without the *“SHA-224 negative test”* or the
  `-engine_impl` flag (which disables OpenSSL's software
  fallback when the engine does not implement a digest),
  the operator cannot tell whether DOCA SHA ran or
  whether OpenSSL silently used its built-in SHA. The
  *prove-offload* pattern is the load-bearing primitive
  of this skill — the verified pattern lives in
  [`## Observability`](#observability) and the worked
  example lives in the shipped `engine_readme.md`.
- **The engine offloads ONLY one-shot SHA-1 / SHA-256 /
  SHA-512.** Per the shipped `engine_readme.md`, the engine
  offloads OpenSSL SHA-1, SHA-256 and SHA-512 and is built
  on the EVP_Digest one-shot interface. Anything else — SHA-224, MD5, SHA-3,
  HMAC-SHA, true incremental SHA via repeated
  `EVP_DigestUpdate` — is either silently handled by
  OpenSSL's software path (without `-engine_impl`) or
  fails (with `-engine_impl`). The shipped `engine_readme.md`
  documents this surface explicitly.

## Capabilities and modes

The DOCA SHA Offload Engine is a **dynamic OpenSSL
ENGINE** shipped as `libdoca_sha_offload_engine.so`
under `${DOCA_DIR}/tools/doca_sha_offload_engine/`, using
DOCA's `doca-sha` library and OpenSSL ≥ 1.1.1. There is
no daemon, no CLI of its own, and no programmatic API
specific to the engine; the surface is *the OpenSSL
ENGINE API*.

### Algorithm-coverage matrix

Per the shipped `engine_readme.md`:

| OpenSSL EVP digest | What the engine does |
| --- | --- |
| `EVP_sha1()` | Offloads to DOCA SHA (one-shot, via the EVP_Digest interface). |
| `EVP_sha256()` | Offloads to DOCA SHA (one-shot). |
| `EVP_sha512()` | Offloads to DOCA SHA (one-shot). |
| `EVP_sha224()`, `EVP_sha384()`, `EVP_sha3_*`, `EVP_md5()` | NOT offloaded. Without `-engine_impl`, OpenSSL falls back to its built-in software SHA. With `-engine_impl`, the digest call fails (this is the basis of the "prove offload actually engaged" pattern). |
| Streaming / chained `EVP_DigestInit_ex` → `EVP_DigestUpdate` → `EVP_DigestFinal_ex` | Not part of the documented surface. Per the shipped `engine_readme.md`, the engine is built on the one-shot `EVP_Digest` API; the readme does not state how (or whether) a chained Init → Update → Final sequence is offloaded, so treat it as **unverified**, not as supported. If an existing application uses this pattern, do not claim it is offloaded without evidence that the engine computed those digests (see [`## Observability`](#observability)), and expect the full message to have to fit one DOCA SHA call. Workflows that genuinely require incremental hashing are outside the engine's surface — route to `../../libs/doca-sha/CAPABILITIES.md` (`doca-sha/CAPABILITIES.md`) and the partial-hash task there. This row is authoritative; other files point here. |

### Engine vs library: selection rule

| User situation | Right surface | Why |
| --- | --- | --- |
| Existing OpenSSL-based pipeline doing SHA-1 / SHA-256 / SHA-512; wants offload with no code change | **This engine.** | Drop in via the `openssl engine dynamic` load pattern; the only application change is the `ENGINE_load_dynamic` block from the shipped `engine_readme.md`, or even less if the user can rely on an `openssl.cnf` engines section. |
| New SHA-using pipeline being authored from scratch | `../../libs/doca-sha/` (`doca-sha/SKILL.md`). | The library exposes both one-shot and partial-hash tasks, the full cap-query surface, and the DOCA Core context lifecycle. The engine is a deliberate subset; the library is the full surface. |
| Existing OpenSSL pipeline needing offload for an algorithm the engine does NOT cover (SHA-224, SHA-3, HMAC-SHA) | Neither this engine, nor doca-sha directly for that algorithm. | DOCA SHA's library surface is documented per `../../libs/doca-sha/CAPABILITIES.md` (`doca-sha/CAPABILITIES.md`); the engine restricts to one-shot SHA-1 / 256 / 512. The agent surfaces the gap honestly. |
| Existing pipeline that requires TRUE incremental hashing (gigabytes-into-one-digest with chunks too large for one DOCA SHA task) | `../../libs/doca-sha/` (`doca-sha/SKILL.md`) directly, using the partial-hash task. | The engine's one-shot path requires the full message fit in a single DOCA SHA call; the partial-hash task in the library exists for exactly this case. |

The selection rule is the load-bearing piece. The agent
must surface the engine-vs-library choice to the user
before recommending the engine.

### PCIe-address configuration

The engine binds the DOCA SHA device at PCIe address
`03:00.0` by default (the shipped `engine_readme.md`
example). To use a different device:

1. **Run-time override via the `set_pci_addr` ctrl-cmd.**
   The engine lists a ctrl-cmd named `set_pci_addr`
   (STRING input) in its `openssl engine -vvv` output; it
   sets the PCIe address at engine init time.
   The CLI invocation pattern is `openssl engine
   dynamic -pre SO_PATH:... -pre LOAD -pre "set_pci_addr:<bdf>"`;
   the programmatic equivalent is
   `ENGINE_ctrl_cmd_string(e, "set_pci_addr", "<bdf>", 0)`
   per the shipped `engine_readme.md`.

   **The override is per process.** A `-pre "set_pci_addr:<bdf>"`
   on an `openssl engine` command applies only to that `openssl`
   process. A later, separate `openssl dgst -engine <path>` or
   `openssl speed -engine <path>` loads the engine again with the
   `03:00.0` default unless it gets the address too. To make the
   address apply to every `openssl` process (and to applications that
   load OpenSSL's configuration), put it in an engine section of the
   OpenSSL configuration file and point `OPENSSL_CONF` at that file.
   With OpenSSL's standard engine-configuration module, keys other
   than `engine_id`, `dynamic_path`, `init` and `default_algorithms`
   are passed to the engine as ctrl-cmds in file order, so
   `set_pci_addr` must come before `init`:

   ```ini
   openssl_conf = openssl_init
   [openssl_init]
   engines = engine_section
   [engine_section]
   doca_sha = doca_sha_section
   [doca_sha_section]
   engine_id = doca_sha_offload_engine
   dynamic_path = /opt/mellanox/doca/tools/doca_sha_offload_engine/libdoca_sha_offload_engine.so
   set_pci_addr = <bdf>
   init = 1
   ```

   Confirm the key names against the `config(5)` man page of the
   installed OpenSSL version; if your probe needs `-pre NO_VCHECK:1`,
   the configuration-file load may be rejected by the version
   check — then separate `openssl dgst` / `speed` processes cannot
   select a non-default device: use the programmatic load below, or
   stop and report rather than measure the default device. After
   switching to the file, re-run the verification loop in
   `TASKS.md ## test` with `-engine doca_sha_offload_engine`.

The agent's rule: surface the `03:00.0` default and the
`set_pci_addr` override to the user. On
stock installs `03:00.0` may or may not be the right
device; the operator must check (`doca_caps --list-devs`
or platform-specific PCIe inspection per
`doca-setup/SKILL.md`).

### Engine-load pattern (the documented surface)

Two load patterns, both verified in the shipped
`engine_readme.md`:

1. **CLI:**
   ```
   openssl engine dynamic \
       -pre NO_VCHECK:1 \
       -pre SO_PATH:${DOCA_DIR}/tools/doca_sha_offload_engine/libdoca_sha_offload_engine.so \
       -pre LOAD \
       -vvv -t -c
   ```
   On success the loader prints the engine name
   (`doca_sha_offload_engine`), the available digests
   (`[SHA1, SHA256, SHA512]`), and the `set_pci_addr`
   ctrl-cmd descriptor.
2. **Programmatic:** per the shipped readme,
   ```
   ENGINE *e;
   /* C does not expand ${DOCA_DIR} inside a string literal: build the path
      at run time (needs <stdio.h>, <stdlib.h>, <limits.h>), or use the
      literal absolute path that `ls` printed in TASKS.md ## configure. */
   const char *doca_dir = getenv("DOCA_DIR");
   char doca_engine_path[PATH_MAX];
   const char *doca_engine_pci_addr = "<bdf>"; /* operator-selected DOCA SHA device */
   snprintf(doca_engine_path, sizeof(doca_engine_path),
            "%s/tools/doca_sha_offload_engine/libdoca_sha_offload_engine.so",
            doca_dir ? doca_dir : "/opt/mellanox/doca");
   ENGINE_load_dynamic();
   e = ENGINE_by_id(doca_engine_path);
   if (e == NULL) goto no_engine;
   if (!ENGINE_ctrl_cmd_string(e, "set_pci_addr", doca_engine_pci_addr, 0) ||
       !ENGINE_init(e)) { ENGINE_free(e); goto no_engine; }
   if (!ENGINE_set_default_digests(e)) {
       ENGINE_finish(e); ENGINE_free(e); goto no_engine; }
   ```
   Unload mirrors it: `ENGINE_unregister_digests(e)` →
   `ENGINE_finish(e)` → `ENGINE_free(e)`.

The agent quotes the shipped path verbatim
(`${DOCA_DIR}/tools/doca_sha_offload_engine/libdoca_sha_offload_engine.so`)
rather than inventing one. `${DOCA_DIR}` is shell notation: in a
shell command it expands, but in C source it must be resolved at
run time (as above) or replaced with the absolute install path
(`/opt/mellanox/doca/...` on a standard install). Check the
`snprintf` return value against the buffer size in real code.

### Message-size window: when offload is a perf win

The engine offload adds a round-trip cost (the engine
hands the message to DOCA SHA, waits for completion,
returns to the OpenSSL caller). For small messages the
round-trip cost dominates the SHA compute itself; for
large messages it amortizes. Three sub-classes:

| Message size class | Typical engine vs CPU result | Tuning that matters |
| --- | --- | --- |
| Small (e.g. ~10 KB) | CPU SHA may match or beat the engine without `-async_jobs`; `-async_jobs` enables asynchronous engine batching and changes the picture per the shipped `engine_readme.md` `openssl speed` examples. | `-async_jobs 256` (or workload-appropriate value); `-multi <N>` for multi-threaded scaling. |
| Medium (e.g. ~100 KB) | Engine + `-async_jobs` is expected to win; confirm by measurement. | `-async_jobs`. |
| Large (e.g. ≥1 MB) | Expected to favor the engine, even synchronous, because the round-trip cost amortizes — but this is not a documented measurement; the shipped examples cover only 10 000-byte messages. Measure with `openssl speed -bytes <size>` before claiming a win. | The shipped `engine_readme.md` examples use 10 000-byte messages with and without `-async_jobs 256` and `-multi 8`. |

The exact crossover point depends on the DOCA SHA device,
the CPU's SHA-instruction-set support (SHA-NI), the
OpenSSL version, and the workload's concurrency. The
agent does NOT quote a crossover from memory; the
`openssl speed` comparison pattern in
[`TASKS.md ## test`](TASKS.md#test) is the way to capture
it on the user's actual hardware.

## Version compatibility

Device gate: the SHA engine exists only on BlueField-2; BlueField-3 has no
SHA acceleration engine, so the offload engine cannot accelerate there.

For the canonical DOCA version-detection chain, the
four-way match rule, NGC container semantics, and the
headers-win-over-docs rule, see
`doca-version/SKILL.md`. The body
lives there; this skill does not duplicate it.

**The `doca-sha-offload-engine`-specific overlay** is:

- **The engine depends on `doca-sha`** (the package
  depends on `doca-sdk-sha`). The version of the installed
  `doca-sha` (`pkg-config --modversion doca-sha`) is the
  authoritative DOCA-side pin. The four-way match across
  `doca-common`, `doca-sha`, and the rest of the install
  must hold per
  `doca-version CAPABILITIES.md ## Version compatibility` (`doca-version/CAPABILITIES.md#version-compatibility`).
- **OpenSSL ≥ 1.1.1** per the shipped `engine_readme.md`. The
  shipped `engine_readme.md` documents testing on OpenSSL
  1.1.1f (Ubuntu 20.04) and OpenSSL 3.0.2 (Ubuntu 22.04). OpenSSL 3.x
  deprecates the ENGINE API in favor of PROVIDERS, but
  still supports ENGINEs via the legacy code path
  (per the OpenSSL upstream documentation on
  `openssl.org/docs/manmaster/man7/migration_guide.html`).
  The engine loads on OpenSSL 3.x via the legacy ENGINE code
  path (tested on 3.0.2 per `engine_readme.md`) with an unchanged
  load pattern; later 3.x releases are untested here and may
  remove legacy ENGINE support, so plan a migration to the
  `doca-sha` library (or a PROVIDER, if NVIDIA ships one) for
  long-lived deployments.
- **The ENGINE-vs-PROVIDER question.** This skill does
  not ship a PROVIDER version of the offload (the
  shipped artifact is an ENGINE, not a PROVIDER). On a
  pure OpenSSL 3.x deployment where the operator has
  moved to PROVIDERS exclusively, the engine still works
  (legacy code path) but is not the long-term answer; the
  agent surfaces that as a forward-looking concern
  without inventing a PROVIDER artifact that does not
  exist.
- **OpenSSL development headers** (`libssl-dev` on
  Ubuntu, `openssl-devel` on RHEL) are needed only by
  applications that call the ENGINE API programmatically.
  The agent routes the package-name lookup through
  `doca-setup/SKILL.md` rather than quoting from memory.
- **No version literal from memory** for DOCA. The
  agent quotes versions observed from the user's host.

## Error taxonomy

The engine's error surface combines the OpenSSL load /
register path with the DOCA SHA runtime path. The layers,
in escalating order:

1. **Load-layer.** `openssl engine dynamic -pre LOAD
   ...` (or `ENGINE_load_dynamic` /
   `ENGINE_by_id`) fails to find or open the `.so`.
   Causes: wrong `SO_PATH`, missing OpenSSL headers /
   ABI mismatch (the engine was built against one
   OpenSSL version and is being loaded by another),
   missing transitive dependencies (the engine's `.so`
   pulls in `libdoca_sha.so` and other DOCA shared
   objects). Routing: confirm the path is the verified
   `${DOCA_DIR}/tools/doca_sha_offload_engine/libdoca_sha_offload_engine.so`;
   run `ldd` on the engine `.so` to surface missing
   dependencies; confirm the OpenSSL on the host
   matches the OpenSSL the engine was built against.
2. **Register-layer.** Engine loaded but the digests
   are not registered, OR the `set_pci_addr` ctrl-cmd
   was rejected, OR `ENGINE_set_default_digests`
   returns failure. Causes: the configured PCIe
   address is not a valid DOCA SHA device; the device
   exists but DOCA cannot bind it (driver / firmware
   precondition not met). Routing: verify the device
   via `doca_caps --list-devs`; route to
   `doca-caps TASKS.md ## run` (`doca-caps/TASKS.md#run`)
   for the capability snapshot.
3. **Runtime-layer.** Engine registered; a specific
   digest call returns an error. Common sub-causes:
   message size exceeds the DOCA SHA cap-reported
   maximum source buffer size (per
   `../../libs/doca-sha/CAPABILITIES.md#capabilities-and-modes` (`doca-sha/CAPABILITIES.md#capabilities-and-modes`)
   `doca_sha_cap_get_max_src_buf_size`); destination
   buffer too small; transient device errors. The
   engine reports these through DOCA logging.
4. **Engine-not-engaged (silent fallback).** The
   `openssl dgst` call completed and produced a correct
   hash, but DOCA SHA never ran — OpenSSL fell back to
   software SHA because the engine was not loaded, the
   engine was loaded but the digest was not in
   `[SHA1, SHA256, SHA512]`, or the engine was loaded
   but `ENGINE_set_default_digests` was not called.
   This is the *most* common silent failure mode for
   this skill and is the reason the `-engine_impl` /
   SHA-224 verification pattern exists per
   [`## Observability`](#observability).
5. **Version.** Cross-cutting partial-install /
   mixed-version per
   `doca-version CAPABILITIES.md ## Version compatibility` (`doca-version/CAPABILITIES.md#version-compatibility`).
   OpenSSL 1.1.1 vs 3.x; DOCA versions across host vs
   container.
6. **Cross-cutting.** The earlier layers are clean, which points to (but does not prove) a cause below DOCA — mlx5
   driver, firmware on the SHA-capable device,
   hugepages, NUMA. Route to
   `doca-debug TASKS.md ## debug` (`doca-debug/TASKS.md#debug`)
   and
   `doca-setup TASKS.md ## debug` (`doca-setup/TASKS.md#debug`).

For the cross-library `DOCA_ERROR_*` taxonomy, see
`doca-programming-guide CAPABILITIES.md ## Error taxonomy` (`doca-programming-guide/CAPABILITIES.md#error-taxonomy`).

## Observability

The engine's observability surface combines OpenSSL-side
visibility (the `openssl engine dynamic` loader's verbose
output) with DOCA-side logging. Specifically:

- **`openssl engine dynamic -vvv -t -c` output.** On
  successful load the verified output per the shipped
  `engine_readme.md` prints the engine name, the available
  digests (`[SHA1, SHA256, SHA512]`), the `[available]`
  marker, and the `set_pci_addr` ctrl-cmd descriptor.
  This is the agent's first observability signal —
  *“did the engine load and register the right
  digests?”*.
- **The *“prove offload actually engaged”* pattern.**
  This is the load-bearing observability primitive of
  this skill. Two techniques, using the shipped
  `engine_readme.md` invocations:
  - **`-engine_impl` for an algorithm the engine
    supports.** Run `openssl dgst -sha256 -engine
    <path> -engine_impl`; `-engine_impl` disables
    OpenSSL's software fallback, so a successful
    output proves the engine actually computed the
    hash.
  - **The SHA-224 negative test.** Run `openssl dgst
    -sha224 -engine <path> -engine_impl`; SHA-224 is
    NOT in the engine's covered set, and the
    `-engine_impl` flag prevents OpenSSL from falling
    back to software SHA. The expected output is an
    error, and the error proves OpenSSL consulted the
    engine and the engine did not implement SHA-224 only
    when it passes a two-step check: (1) the engine load
    probe (`openssl engine dynamic ... -vvv -t -c`) succeeded
    in the same session and printed the engine name,
    `[SHA1, SHA256, SHA512]` and `set_pci_addr`; (2) the
    SHA-224 run then fails with a digest-rejection error
    from the engine (`Error setting digest` per the shipped
    readme; other OpenSSL builds may phrase it differently,
    e.g. "not supported") with no engine-load error
    (`SO_PATH` not found, `LOAD` failed, `ldd` dependency
    missing) before it. Do not decide on the string alone:
    a load-time failure can print similar text. Any other
    error, or a failed step 1, is NOT a pass: it means the engine never loaded, so route to
    `TASKS.md ## debug` layer 1 or 2. Without this test, the
    operator cannot distinguish *“the engine works”*
    from *“OpenSSL is silently using software SHA”*.
- **`openssl speed` for performance characterization.**
  Per the shipped `engine_readme.md`, the documented invocations
  use `openssl speed -evp <alg> -bytes <N> -elapsed`
  with and without `--engine <path>`. The agent runs
  both, with and without `-async_jobs`, to characterize
  the message-size window per
  [`## Capabilities and modes`](#capabilities-and-modes).
- **DOCA log levels.** `DOCA_LOG_LEVEL` applies per
  `doca-debug CAPABILITIES.md ## Observability` (`doca-debug/CAPABILITIES.md#observability`).
  The engine reports its own diagnostics through DOCA
  logging.
- **`ldd <engine.so>` for the load-layer check.** Useful
  when the engine fails to load and the operator needs
  to confirm transitive dependencies are present.

For env-side observability (PCIe scans, firmware
introspection) see
`doca-setup CAPABILITIES.md ## Observability` (`doca-setup/CAPABILITIES.md#observability`).
For doca-sha-library-side observability see
`../../libs/doca-sha/CAPABILITIES.md#observability` (`doca-sha/CAPABILITIES.md#observability`).

## Safety policy

> **Overlay on the bundle-wide hardware-safety meta-policy.** The rules below are this skill's per-artifact overlay on the cross-cutting rules in `doca-hardware-safety` CAPABILITIES.md ## Safety policy (`doca-hardware-safety/CAPABILITIES.md#safety-policy`) (specifically ### Per-artifact overlay pattern (`doca-hardware-safety/CAPABILITIES.md#per-artifact-overlay-pattern`)). When the two layers disagree, the stricter wins; when either layer says STOP, the agent stops.

The engine binds to a specific PCIe device (the DOCA
SHA accelerator) and runs as a shared object loaded by
the application's OpenSSL. The artifact-specific
overlay:

- **Verify offload before quoting any perf claim.** The
  prove-offload pattern in
  [`## Observability`](#observability) is the
  load-bearing safety primitive of this skill. Quoting a
  *“DOCA SHA offload win”* without first running the
  SHA-224 negative test or the `-engine_impl` flag is
  the canonical *“we measured the wrong thing”* failure
  mode — the operator may be benchmarking OpenSSL's
  software SHA against itself.
- **PCIe-address binding is a credential.** The
  `set_pci_addr` ctrl points the engine at a specific
  device; on multi-tenant hosts where multiple
  accelerators exist, the operator must confirm the
  chosen PCIe address belongs to the workload's
  intended device. Routing through
  `doca-caps/SKILL.md` and
  `doca-setup/SKILL.md` is the
  agent's first move.
- **OpenSSL 3.x deprecation warnings are not blockers
  but they are signals.** Loading an ENGINE on OpenSSL
  3.x may log deprecation warnings per OpenSSL's
  upstream guidance. The engine still functions; the
  agent surfaces the deprecation as a forward-looking
  concern (PROVIDERS are the OpenSSL 3.x answer) but
  does not invent a PROVIDER artifact that the bundle
  does not ship.
- **Do not invent OpenSSL flags or engine ctrl-cmds.**
  The documented surface is `-pre NO_VCHECK:1`, `-pre
  SO_PATH:...`, `-pre LOAD`, `-pre "set_pci_addr:..."`,
  `-vvv -t -c`, `-engine <path>`, `-engine_impl`,
  `-async_jobs <N>`, `-multi <N>`. Anything beyond
  those is either application-side OpenSSL surface
  (route via
  `doca-public-knowledge-map/SKILL.md`
  to the OpenSSL upstream docs on `openssl.org`) or a
  hallucination.
- **Hardware-safety meta-policy applies to host-side
  changes.** Any host-side change the engine needs to
  cope with — firmware burn on the SHA-capable device,
  BlueField BFB reflash, host kernel boot parameter
  changes — runs through the cross-cutting meta-policy
  in
  `doca-hardware-safety/SKILL.md`,
  not through this engine's load-pattern.

## Public-source pointer

The canonical public sources for this engine are:

- The **DOCA SHA** programming guide page on
  `docs.nvidia.com/doca/sdk/`, reached via
  `doca-public-knowledge-map/SKILL.md`.
- The **OpenSSL ENGINE** upstream documentation on
  `openssl.org/docs/man1.1.1/man1/openssl-engine.html`
  and the `EVP_Digest` man page at
  `openssl.org/docs/manmaster/man3/EVP_Digest.html`
  (both cited in the shipped `engine_readme.md`).
- The shipped `engine_readme.md` next to the engine under
  `${DOCA_DIR}/tools/doca_sha_offload_engine/`.

Do not invent OpenSSL flags, engine ctrl-cmd names,
DOCA SHA symbols, or message-size crossover literals
beyond what those sources document.
