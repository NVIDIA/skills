# Version-sensitive diagnostic priors

Use the CLI 5.1.0 evidence in the shared CLI contract. Some priors differ
between CLI 5.0.0 and 5.1.0, so identify which version produced a failure
before applying a prior. Treat these as hypotheses and recheck local help,
metadata, source, and exact reproduction.

## CLI environment and discovery

- `holoscan` resolves from `PATH`. A stale shell, a `uv tool` installation, or
  another virtual environment can run a different CLI than the committed pin;
  compare `version --json` and `env-info --json` (`cli.environment` and
  `cli.environment_prefix`) with `requirements.txt`, the module's pins, or the
  version recorded for a standalone application.
- Inside a container, the CLI comes from the image. holoscan-applications'
  `Dockerfile` installs `requirements.txt` when the image is built, so an image
  reused with `--no-docker-build` after a pin change keeps the old CLI and test
  driver. Compare outer and container `env-info --json`.
- The root is discovered by walking up from the current directory; in
  holoscan-applications it is the directory containing
  `applications/<name>/metadata.json`, and a standalone application's root
  holds its own `metadata.json`. Compare with an explicit global
  `--project-root` or `HOLOSCAN_CLI_ROOT`, and read the root source in a dry
  run.
- Never prefix `holoscan` with `sudo`; it can create root-owned environments
  and artifacts. Use `--as-root` only for an approved operation that requires
  it.
- The `5.0.0` and `5.1.0` wheels declare `>=3.11,<3.15`; the older published
  `5.0.0a1` wheel declares `<3.14`. Preserve a requested alpha pin by
  selecting an interpreter its metadata allows, such as 3.12 or 3.13, only for
  that environment. Inspect package metadata before diagnosing a 3.14
  failure; do not reject 3.14 for all CLI 5.x builds or bypass metadata. See
  "Python and CLI version" in the Holoscan CLI configuration reference.
- In a Python-capable module, `uv run` without `--only-group dev` also
  resolves `holoscan-core-cu13`, which fails on hosts older than glibc 2.39.
  The generated guidance uses `uv run --only-group dev`.

## Base image and SDK selection

The selection order, SDK discovery, and SDK 5 constraints are in "Base image
and SDK selection" in the Holoscan CLI configuration reference; these entries
map symptoms to that section.

- `No default Holoscan SDK base image is configured`: no base image was
  selected. Choose a matching development image as that section describes; do
  not add a default to shared files such as holoscan-applications'
  `Dockerfile`.
- A standalone application has no `Dockerfile`. Because its folder is the
  project root, the CLI's search continues above it: the container preview's
  `-f` option names the nearest `Dockerfile` in a parent directory, even an
  unrelated one, or else a missing `<root>/Dockerfile` whose image build
  fails. Run it with `--local` and a compatible SDK, or add a `Dockerfile`
  that installs the CLI; a base image alone does not fix it.
- Missing registry authentication can look like a generic pull error. Identify
  the registry boundary without requesting or printing credentials.
- `Could not find a configuration file for package "holoscan" that is
  compatible with requested version "5.0"`, listing an older
  `holoscan-config.cmake`: a `--local` command selected an SDK older than the
  project's minimum. Select a compatible SDK with `HOLOSCAN_SDK_ROOT` or
  `--local-sdk-root`, or use the container path; do not lower the
  application's version requirement or change the host SDK.
- A standalone Module that configured against a `holoscan-sdk` build inside or
  beside it with CLI 5.0.0 configures against `/usr` or `/opt/nvidia/holoscan`
  with 5.1.0; name that build with `--local-sdk-root` or `HOLOSCAN_SDK_ROOT`.
- `[tool.holoscan]`: CLI 5.1.0 reads its shared keys at any project root and
  fails with `can be set only at a Module root` when `ctest-script` or
  `search-paths` appears outside a Module. CLI 5.0.0 ignores the table outside
  a Module root, so a table added there has no effect; use the command option
  or its environment variable instead.

## Syntax and metadata

Template selection, languages, registration, and the SDK floor are in
"Templates and SDK floor" in the Holoscan CLI configuration reference; the
creation entries below map symptoms to that section.

- Local help is the accepted-syntax authority. Older READMEs, tutorials, and
  templates can contain launcher commands or retired flags; translate them to
  the local `holoscan` help.
- Inside holoscan-applications, `holoscan create <name>` without
  `--template application` plans a `holoscan-<name>/` Module repository
  rather than an application, unless `HOLOSCAN_CLI_CREATE_TEMPLATE` selects
  the application template; the preview's `Template:` line shows which. A
  Module plan there is a workflow error, not a template bug.
- `cookiecutter is required` from a real creation means the CLI's `create`
  extra is not installed.
- For `Template directory .../application does not exist`, check the CLI
  version and the `--template` or `HOLOSCAN_CLI_CREATE_TEMPLATE` value before
  changing tools. CLI 5.0.0 has no packaged application template, so it reads
  `application` as a directory; run that creation through an isolated
  `uvx --from 'holoscan-cli[create]'` instead of changing the checkout's pin.
  In 5.1.0, whose message also lists the packaged templates, the value is a
  path, such as `./application`, that names a missing directory; fix the path.
- After a CLI 5.0.0 creation into `applications/`, configure can fail with an
  unknown-command error: 5.0.0 appended a registration line in another format,
  and holoscan-applications does not define that macro. Replace the line with
  `add_holoscan_application(<name>)` where `CONTRIBUTING.md` says. Without
  that file, the 5.0.0 preview lists the edit, but the real creation skips it.
- A clean `create --dryrun` does not prove the real creation, which alone runs
  the template's checks: an SDK minimum below 5.0.0, including a configured
  base SDK version that an explicit `--context holoscan_version=<version>` did
  not override, or an invalid or reserved name fails only then. CLI 5.0.0
  also rejects `--language python` alone for the Module template.
- `HOLOSCAN_CLI_BUILD_LOCAL=false` no longer selects local execution; since
  5.0.0, common true and false spellings parse as booleans.
  `HOLOSCAN_CLI_ALWAYS_BUILD=false` makes `run` skip image and project builds,
  so it can execute a stale image or executable, and makes other commands skip
  the image build. The repository CI driver forces it on.
- Pass dash-leading app arguments with equals, for example
  `--run-args="--flag value"`.
- Metadata commands are argv, not shell snippets; 5.1.0 splits a mode's
  `run.command` before expanding path placeholders, so an expanded path with
  spaces stays one argument. Only normal `run-container ... --` has shell
  semantics; a custom entrypoint receives argv.
- In 5.1.0, arguments after `--` reach `cmake --build` for `build` (a second
  `--` reaches the native build tool), `docker build` for `build-container`,
  and the application for `run`. CLI 5.0.0 rejects them there with
  `unrecognized arguments`.
- `--build-with` replaces the mode operator list. `--configure-args` and
  Docker argument layers append; inspect the effective preview and preserve
  required devices, mounts, dependencies, and environment. Dry runs hide
  `--docker-opts` and CMake option values.
- An application defines top-level `run` or `modes`, not both. Multiple modes
  require a default. `.github/scripts/validate_metadata.py` checks metadata
  against the installed CLI's schemas.
- CLI 5.0.0 and 5.1.0 do not expose the `workflow` project type. CLI 5.1.0
  also removed GXF extension support: no `gxf_extension` project type or
  schema, no `GXF` language, and no extension test scope.
- `holoscan build --benchmark` runs SDK 4 patch scripts from
  `benchmarks/holoscan_flow_benchmarking/` under the project root;
  holoscan-applications has none, so the command fails before building. SDK 5
  flow benchmarking uses explicit instrumentation from Holoscan Benchmarks.

## Tests and repository checks

- `status --json` build markers do not prove compilation or tests. Host changes
  do not update an already-built project image.
- `holoscan test` takes no mode and does not inherit mode CMake options. Pass
  them as one semicolon-separated `--cmake-options` value; a test run without
  them is configured differently from that mode's build.
- In 5.0.0 and 5.1.0, `test` composes one `bash -c` string: the joined
  `--cmake-options` value sits inside double quotes, and `--ctest-options` and
  reporting values are unquoted. A `$`, backtick, quote, or separator in them
  changes the command before CTest runs, so compare the previewed command with
  the intended arguments before treating the result as a test failure.
- In container mode, `test` resolves its CTest driver inside the image unless
  `HOLOSCAN_CLI_CTEST_SCRIPT` names another. A missing or stale image-side
  driver is distinct from an application test failure.
- In 5.0.0 and 5.1.0, the CLI that composes the test command adds a shell
  check that uses `xvfb-run` when available and otherwise warns and runs
  `ctest` directly, and passes `CTEST_SOURCE_DIRECTORY="$PWD"` for the active
  project root. The shell that runs the command evaluates both: in container
  mode the host CLI composes it and the image's shell runs it, so check
  `xvfb-run` in the image, where the CTest script is also resolved; with
  `--local`, check the host. An unconditional `xvfb-run` means the composing
  CLI predates 5.0.0, and a source directory under site-packages points to a
  stale image-side `container.ctest`. Diagnose that boundary before changing
  dependencies.
- Every test run of the bundled driver empties and reuses `build-<project>`
  (`build-` for repository-wide tests). It scopes applications, operators,
  and packages, but not Modules, so a Module's `test` runs the
  repository-wide suite in `build-`. A C++-only Module's name without
  `--language cpp` matches its package project instead (`Defaulting to ''`):
  `test` then uses `build-<module>`, and `build` passes an unused `PKG_`
  option rather than the Module's own.
- In a module created by CLI 5.0.0, the root `CMakeLists.txt` adds
  `applications/` before `enable_testing()`, so tests registered by a demo
  application added there later never run.
- `--ctest-options=--no-tests=error` turns an empty selection into a failure.
  Hosted CI runs SDK-free tests with both language scopes disabled: a test
  registered inside a language scope never runs there, and a test outside it
  must not need the SDK, a GPU, or external data.
- `python .github/scripts/holoscan_ci.py` stops at the first failing lifecycle
  command and rejects invalid selectors, unsupported languages, and ambiguous
  or conflicting duplicate application records. It dry-runs `run <app> ci` only
  for applications with a `ci` mode and `test` for every application. With
  `--execute` it builds and runs instead, so every application's SDK and
  hardware prerequisites must be present.
- When a project declares both C++ and Python, an omitted `--language`
  selects Python and prints a notice on stderr. For a Module, 5.0.0 and 5.1.0
  `build` and `test` also pass `HOLOSCAN_<MODULE>_BUILD_CPP` and
  `HOLOSCAN_<MODULE>_BUILD_PYTHON`, so `--language cpp` skips the Module's
  Python bindings.

## Lint

- `holoscan lint` from the root runs pre-commit with `--all-files`, which
  checks tracked files only, so new untracked files pass unchecked; a path
  argument also checks untracked, unignored files under that path. Hook
  environments are fetched on first use, so a blocked network fails before any
  check runs.
- When pre-commit is missing, `lint` installs the root `requirements-lint.txt`
  or `pre-commit` (5.1.0 adds `nodeenv>=1.11.1`) with pip; an environment
  created by `uvx` or `uv tool` has no pip and fails with a message saying
  so. Without a `.pre-commit-config.yaml`, 5.0.0 and 5.1.0 warn and exit zero,
  which is not a lint pass, and `--dryrun` does not show it.
- holoscan-applications' metadata hook runs in its own pre-commit environment
  with pinned `holoscan-cli` and `jsonschema` that must stay aligned with
  `requirements.txt`. A metadata failure after a pin change in only one of
  them points to that mismatch.
- The copyright hook requires an Apache-2.0 SPDX identifier and the current
  UTC year in at least one notice of each changed file, comparing against
  `COPYRIGHT_BASE_REF` when it is set. It reports errors without rewriting
  notices.

## Containers and output

- Container commands mount the project root at the container path that the
  preview's `-v` option shows, and each `--add-volume` path at
  `/workspace/volumes/<basename>`. Host paths passed
  through `--run-args` or `--cmake-options` do not exist in the container.
- `--forward-env` forwards a value, not the file or directory it names. Check
  both the container path and its mount when diagnosing overrides.
- Display forwarding is auto-detected; `--ssh-x11` and `--enable-x11` are
  deprecated. Exit zero does not prove correct pixels or recordings.
- CLI 5.0.0 could leave a container running after a signal when its stderr
  was a closed pipe, for example after a `| tee` reader exited; 5.1.0 stops
  it. After an interrupted or timed-out container command, look for remaining
  task-owned containers before rerunning.
- Root operations can leave foreign-owned build, data, engine, or output files.
  Check ownership before editing source.

## Module install, package, and consumers

- `install --dev` changes a Python environment immediately; in a standalone
  Module it uses the Python in a temporary development container unless
  `--local`, a true `HOLOSCAN_CLI_BUILD_LOCAL`, or `--site-dir` selects
  another location, so a host consumer does not see it, and the
  registration outlasts that container only under the mounted root, such as a
  user site in `<root>/.local/`. With `--local` or a true
  `HOLOSCAN_CLI_BUILD_LOCAL` it uses the Python that runs the CLI (its virtual
  environment, or the user site outside one); under `uv run`, that is the
  module's own environment, not necessarily the consumer's. `--site-dir`
  registers in the given directory instead. Compare the `.pth` path it
  prints with the consumer's
  site-packages. In 5.1.0 it registers the build's `python/lib` with a
  `holoscan-<name>-dev.pth` file for modules whose build writes Python module
  metadata (5.1.0 `cpp python` and `python` modules). It rejects C++-only and
  5.0.0-created modules, although its preview announces a registration, and
  rejects an installed copy that would shadow the build. `--build-dir`
  selects the build; otherwise the most recently modified one is used. It
  replaces an existing registration of the module, and its output reports
  only the new one. `--dev --uninstall <module>` deletes the module's
  registration by name, whatever build it points to; without a name, as in
  the removal hint that the CLI prints, it deletes every Holoscan development
  registration in that environment. Register only in an environment that no
  other work uses until cleanup ends; check the site-packages that its
  location selects for `holoscan-<name>-dev.pth` and a legacy
  `holoscan_<snake_name>_dev.py`, and do not register over either. Remove
  only a registration that the task created, naming the module and using the
  registration's location, that is, the same `--local` or `--site-dir` and
  the same `HOLOSCAN_CLI_BUILD_LOCAL` value: a removal that resolves to
  another location, such as the container, leaves it in place. Then check a
  new Python process. CLI 5.0.0 installs only hooks that a build
  staged as `holoscan_<snake_name>_dev.py`, which its template never stages.
- 5.1.0 modules import as `holoscan.<module_slug>`; 5.0.0-created modules
  with bindings expose `holoscan_<module_slug>` and install the
  `holoscan-<name>-python` component instead of
  `holoscan-<module_slug>-python_libs`.
- `package <module>` honors the explicit module, and a real action fails if
  that module produces no CPack configuration, as for a `python` module asked
  for the default DEB. `WHEEL` needs a `pyproject.toml` that builds a wheel
  and the Python `build` package in the environment that runs `package`;
  the generated development group and `Dockerfile` do not install it, and only
  the real action fails with `Python package 'build' is not installed`.
  5.0.0-created modules build no wheel. In 5.1.0,
  `CMAKE_ARGS` and then `--configure-args` reach every generator, so the later
  value for an option wins; container mode forwards `--configure-args` but
  needs `--forward-env CMAKE_ARGS` for the host variable, and the preview
  hides both.
- In holoscan-applications, `application.dependencies.modules[]` does not
  provide a Module by itself: the CLI writes
  `external_operators_manifest.cmake`, but the repository's root CMake does
  not include it, and `HOLOSCAN_CLI_LOCAL_<NAME>` overrides only change that
  manifest. A missing module package or target there points to the consumption
  path, not to the module source.
- The CLI parses `application.dependencies.modules[]` on every build and run,
  including dry runs. An entry without `source.git_url` and a full 40-character
  `source.ref` fails with `missing source.git_url or source.ref`, although
  metadata validation passes because the schema does not check these entries.
  Hosted CI's `ci` dry run then fails too.
- A tree built in the development container records container paths, so run
  `cmake --install` for it inside that container rather than on the host.

## Debian consumer prerequisites

An SDK import or SDK container does not prove that `dpkg` knows a package named
`holoscan`. The packaged module template declares
`holoscan (>= <minimum-sdk-version>)`, the Debian alias of `holoscan-cuda-13`
on SDK 5.0 platforms. An SDK container can provide working libraries without
registering that package, as the SDK 4.6.0 CUDA 13 container did. For an
unconfigured module package, compare `dpkg-deb --info` with `dpkg-query` in
that consumer before changing producer code. Use the real declared SDK package
or report the format unverified; do not force dependencies or fabricate a
provider package.

## Benchmark restoration

- Flow-tracking instrumentation is a source change. A failed or killed run can
  leave tracing enabled or edits half-applied; compare with the recorded
  baseline.
- A clean source diff does not remove instrumented binaries or cached CMake
  flags. Rebuild normally and rerun a finite smoke mode.
- The flow runner refuses existing trial artifacts and fails on nonzero exits,
  timeouts, leftover processes, and empty logs, but it does not verify that the
  application honored the requested message count.
- Analyzer trimming can leave no retained samples for short runs. Record the
  retained count and every filter rule.
- Runner and analyzer short options differ; inspect both parsers.

## Cache cleanup

- `clear-cache` has destructive-boundary guards, but clearing persisted
  artifacts remains destructive. It acts on every project under the root.
  Without `--build`, `--data`, or `--install` it removes all three, including
  prepared datasets. `test --clear-cache` clears build and install folders.
- Use the narrowest preview, review every path, and obtain approval before
  removing build, data, or install trees.
- A proved stale build from another image, branch, SDK, or user can justify
  `clear-cache --build`; it is not a first-line diagnostic.
