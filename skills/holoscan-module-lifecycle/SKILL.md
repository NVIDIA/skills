---
name: holoscan-module-lifecycle
description: "Develop external Holoscan Modules with the Holoscan CLI and use them in apps: operators, demos, tests, bindings, DEB/WHEEL packaging, clean-consumer proof. Failures: holoscan-app-debug-build-run."
license: Apache-2.0
metadata:
  author: "Holoscan Team <holoscan-team@nvidia.com>"
  compatibility: "Verified with holoscan-cli 5.1.0 on Python 3.12; its packaged templates generate Holoscan SDK 5 projects"
  github-url: "https://github.com/nvidia-holoscan/holoscan-applications"
  tags:
    - holoscan
    - modules
---

# Holoscan Module lifecycle

## Purpose

Take a reusable Holoscan Module from layout and API contract through producer,
consumer, and clean artifact-install proof. In a standalone module, run
`holoscan` from its activated environment or as
`uv run --only-group dev holoscan`.

A Holoscan Module extends `holoscan::core` with operators, resources, and
helpers for a domain capability, plus examples and tests. Core modules ship
with the SDK; external modules live in their own repositories, and
applications, including those in nvidia-holoscan/holoscan-applications,
consume their installed packages. This skill covers external Holoscan Module
development and consumption. For SDK core-module implementation, follow the
selected SDK checkout’s `modules/DEVELOPER.md` and module-specific guide; do
not apply the external CLI template or packaging workflow to SDK core modules.

## Inputs

Required: the API contract, workspace, identities, SDK floor, license,
maintainer, package formats, and acceptance checks, from the request or an
authoritative repository source. Optional: a consuming application. If
consequential release metadata remains unknown, stop before scaffolding or
packaging rather than guessing.

- a reusable producer/consumer API contract rather than an ordinary app;
- the user-provided standalone module repository, or the parent directory for
  a new one;
- language (`cpp`, `cpp python`, or `python`), module/operator/package
  identities, minimum SDK version, license, maintainer details, and requested
  package formats;
- the consuming application, if any, such as one in a holoscan-applications
  checkout;
- finite producer, consumer, and artifact acceptance checks.

First honor any request for planning only (for example, “do not run commands”);
preserve that restriction when routing. Check the session’s available skill
catalog for the destination skill. Route a concrete failing or wrong
`holoscan` command to `holoscan-app-debug-build-run`. If the matching skill is
unavailable, preserve the handoff context and name the skill to install
instead of broadening this workflow. An ordinary application without a
reusable module API, inside or outside holoscan-applications, is outside this
skill; follow the target repository's own guidance, such as `README.md` and
`CONTRIBUTING.md` in holoscan-applications, or a generated application's
`README.md`. Demo applications that ship inside a module belong here.

## Prerequisites

- For module concepts and producer and consumer walkthroughs, use the
  [Holoscan Modules tutorials](https://github.com/nvidia-holoscan/holoscan-tutorials/tree/main/tutorials/holoscan-modules):
  [create a module](https://github.com/nvidia-holoscan/holoscan-tutorials/tree/main/tutorials/holoscan-modules/create-a-module)
  and [use a module](https://github.com/nvidia-holoscan/holoscan-tutorials/tree/main/tutorials/holoscan-modules/use-a-module).
  Recheck their version-sensitive commands against the selected checkout and
  CLI contract. If they are unavailable, use the summary above, the bundled
  references, and the selected CLI’s packaged template and help; identify the
  unavailable tutorial and do not claim to have checked it.
- Always read the [Holoscan CLI contract](references/holoscan-cli-contract.md)
  and [Holoscan CLI configuration](references/holoscan-cli-configuration.md).
- Read [module development](references/module-development.md) for layout,
  naming, scaffold, metadata, implementation, build, and test scope.
- Read [consumers and packaging](references/module-consumer-packaging.md) when
  a consuming app, Python binding consumer, or binary artifact is in scope.

The module's own `README.md`, `DEVELOPER.md`, and `AGENTS.md`, a consuming
checkout's guidance, local help, schemas, templates, tutorials, and nearby
examples are the live technical authority where they do not conflict with
user, system, or safety constraints.

## Instructions

For a planning-only request, return the proposed workflow and proof requirements
without executing commands or changing files. Otherwise continue below.

At any step, a failing effect-bearing CLI command ends this happy path;
follow Troubleshooting with its exact context. A lint run whose only failure
is that its hooks changed files is the exception: continue with step 9, which
applies those changes and validates again. Parse read-only diagnostic
results and stop only when a failed capability is required by the module,
consumer, packaging environment, or requested proof. For example, a failed
Docker capability blocks a container build; an unavailable display need not
block an explicitly headless consumer.

1. **Preserve and orient.** Record full HEAD, concise status, selected CLI
   version/environment, and discovery output. Preserve the checkout revision
   and unrelated work.
2. **Choose the layout.** Use a standalone `holoscan-<name>` repository with
   its own demo applications. holoscan-applications keeps applications only
   and directs reusable operators and Modules to independent repositories.
3. **Fix identities before files.** Keep display name, `snake_case`
   module/namespace, `holoscan-<kebab-case>` repository/package, and
   `snake_case_op` operator slug consistent.
4. **Scaffold with the packaged template.** Follow the uv-first creation
   sequence in the development reference, from a parent directory outside any
   application checkout. Preview and run the same non-interactive
   `holoscan create` command with explicit language (`cpp`; `cpp python` to
   add Python bindings; or `python` for Python-implemented operators, which
   CLI 5.0.0 rejects) and agreed metadata. Always specify
   `--context holoscan_version=<agreed-sdk-floor>` to override configured or
   template defaults; the verified template rejects SDK floors below 5.0.0,
   and its preview does not check that floor, so confirm the agreed floor is
   5.0.0 or later before the preview. Examples explicitly select 5.0.0; use
   the agreed SDK floor for the actual module. No launcher or
   holoscan-applications checkout is required. Preserve existing Git state;
   reject populated destinations. Inspect generated files and Git status
   before continuing.
5. **Implement the smallest public contract.** Validate metadata, expose one
   useful operator/API, add deterministic tests, and keep a finite demo that
   consumes the same public surface as another project. Add further demo
   applications from the module root with the packaged application template
   through an isolated `uvx --from 'holoscan-cli[create]'`, which leaves the
   module's CLI pins unchanged, also in a module created by CLI 5.0.0; follow
   the development reference, including its `enable_testing()` order. Keep
   demo policy out of the reusable operator.
6. **Build and test honestly.** Preview and run container-first module and demo
   commands with an explicit `--language`: a project may declare both, and a
   C++-only module's name also matches its package project. The module's
   `test` runs its repository-wide suite; combine it with focused pytest or
   CTest targets and report the scope.
7. **Prove a real consumer.** A C++ application consumes the installed package
   with `find_package(holoscan-<name> CONFIG REQUIRED)` and
   `holoscan::<module_slug>`. In holoscan-applications, a metadata dependency
   alone neither fetches nor builds the module; follow the
   [application consumer procedure](references/module-consumer-packaging.md#consume-from-an-application-in-holoscan-applications)
   and do not change the shared root CMake without maintainer agreement. For
   Python, prove `import holoscan.<module_slug>` through one recorded path in
   the [Python consumer procedure](references/module-consumer-packaging.md#python-consumer):
   an `install <module> --dev` registration of the exact build (verified with
   CLI 5.1.0), the module's Python component installed into a task-owned
   prefix, or the wheel in a fresh environment. A `--dev` registration proves
   only the build tree, so prefer the installed component or the wheel when an
   installed artifact must be proved. A module created by CLI 5.0.0 imports as
   `holoscan_<module_slug>` and supports only the installed component. Use
   `--dev` only in a task-owned environment that no other work uses and where
   the module is not registered yet: it replaces an existing registration,
   and removal deletes it by module name. Record the interpreter, build
   directory, location (`--local`, `--site-dir`, or a true
   `HOLOSCAN_CLI_BUILD_LOCAL`), and registration or prefix; always remove that
   registration in the same location, or that prefix, after the consumer
   attempt, also when it fails, and verify it is gone. A failed cleanup ends
   this workflow: run nothing more in that environment, do not package or
   publish, and report incomplete cleanup with the leftover path, also when no
   debugging skill is available. Discard a task-owned disposable environment
   only if the user has already authorized that cleanup; otherwise leave it
   and report its path. A shared environment needs the owner’s repair
   decision.
8. **Package only after behavior proof.** Preview and build the requested
   artifacts, inspect identity/metadata/dependencies/payload, and install each
   format in a clean artifact-only consumer with an import/link and finite
   smoke check. A 5.1.0 `cpp` module builds a DEB; `cpp python`, a C++-only
   DEB and a wheel; `python`, only a wheel. A module created by CLI 5.0.0
   builds only a DEB, also with `cpp python`; no DEB carries the Python
   bindings, so step 7's installed component is their only proof. A wheel
   needs Python 3.12 or later, and its `holoscan-core-cu13` dependency needs
   glibc 2.39 or newer. For DEB, verify
   the declared `holoscan` Debian dependency in the consumer’s package
   database: a successful Python import or C++ build is insufficient. If it is
   absent, report DEB installation unverified and follow the
   [DEB prerequisite guidance](references/module-consumer-packaging.md#clean-consumer-proof);
   do not force dependency checks or claim archive extraction proves installability.
9. **Validate and hand off.** Rerun the producer and clean-consumer checks
   that could run, keep blocked ones reported as unverified, and run
   `git diff --check` and final status. In a dirty checkout, restrict
   auto-fixing lint to task paths; before a requested commit, validate the
   exact candidate change, with new files staged, using the full lint required
   by that repository's guidance in a clean disposable checkout. If that lint
   changes files, apply its fixes to the candidate, rerun the affected checks,
   and validate the updated candidate the same way once; if it fails or
   changes files again, stop and report the remaining diff. If the
   required commands cannot be determined, report lint unverified. Confirm no
   generated artifacts or install prefixes are staged. Do not commit, push,
   upload, publish, or release unless requested.

## Troubleshooting

If an effect-bearing CLI command fails, or a failed read-only diagnostic
blocks a required capability, stop the happy path. Complete any cleanup the
current step guarantees, such as step 7's consumer cleanup, then hand off the
exact command, revision, dirty state, inputs, and observed result to
`holoscan-app-debug-build-run`. If that skill is unavailable, report the
same context and name the skill to install.

## Examples

- Scaffold and package a reusable operator with clean-consumer proof: use this
  skill.
- Add a demo application inside a module, or package a Python-implemented
  module as a wheel: use this skill.
- Package an ordinary app or diagnose a failing build: route out of this skill.

## Limitations

- Preserve unrelated work. Do not reset, clean, remove unrelated files, change
  host configuration, broaden privileges, commit, push, upload, publish, or
  release without authorization.
- Never prefix `holoscan` with `sudo`; obtain approval for `holoscan setup`,
  host packages, host-local execution, root containers, devices/capabilities,
  or permission changes.
- Keep build, data, install prefixes, and package output out of commits.
- Protect credentials, proprietary source, patient data, private media, and
  identifying metadata.
- Claim support, reproducibility, installability, performance, or safety only
  for the producer, artifacts, and clean-consumer evidence actually collected.

## Output

Return layout and identities, public API/demo, metadata and registrations,
preview and real command results, honest test scope, consumer proof, artifact
identity/contents/install results, licensing and publication limits, and final
worktree state.

For a planning-only request, return the proposed order, authoritative metadata
sources, approval boundaries, and proof requirements without claiming results.
