# Application workflow

Use this reference for a non-failing application task in a
holoscan-applications checkout or a standalone application. Validate every
command against the selected CLI's local help.

## Choose the location

Work on an existing application where it lives. For a new application:

- holoscan-applications accepts applications case by case. Its
  `CONTRIBUTING.md` asks contributors to have tests and CI before the first
  contribution (external contributors show passing runs in their own
  repository; NVIDIA teams coordinate SDK, GPU, and hardware needs with the
  maintainers first), to name maintainers who fix CI failures and SDK
  incompatibilities, and often recommends a standalone repository instead.
  Choose it only when the user intends to contribute there.
- Otherwise create a standalone application: a project of its own with its
  own `metadata.json`, which can later become its own repository.
- Demo applications that ship inside a Holoscan Module belong to the module's
  workflow, not this one.

When the intent is unclear, ask before creating files.

## Resolve a holoscan-applications checkout

Keep the initial project/data workspace distinct from the checkout. Look only
at:

1. a path explicitly named by the user;
2. the initial directory's Git root when it is holoscan-applications;
3. an exact `holoscan-applications/` child of the initial directory;
4. an exact conventional location already known to the agent.

Do not recursively scan the home directory or run the CLI merely to test a
candidate. A valid root is one Git checkout containing `README.md`,
`CONTRIBUTING.md`, `docs/ci.md`, a `requirements.txt` that pins
`holoscan-cli`, `applications/CMakeLists.txt` registrations, and
`cmake/HoloscanApplicationHelpers.cmake`. Do not substitute a checkout of
another repository. Record the canonical path, remotes, branch,
full HEAD, and concise status.

Use a current or user-explicit checkout at its existing revision after
reporting provenance and state. Use one auto-discovered checkout only when it
is unambiguous, clean, structurally compatible, and directly official or a
fork with an official upstream. Never fetch, switch, stash, reset, or clean it
without authorization.

For a new app in a clean selected checkout, create an unused task branch from
its current HEAD before editing. A dirty checkout may contain required work;
do not touch overlapping paths or silently substitute another revision.

If no checkout is usable, stop and request explicit authorization to clone,
naming the official repository URL and exact proposed destination. Propose
`<initial-workspace>/holoscan-applications` only when that path is absent, the
workspace is writable, and it is not another Git worktree; do not create it
before the user authorizes both the clone and destination. Never clone into
the workspace root, overwrite an existing destination, or follow a symlink
outside the workspace. After authorization, follow the rolling-main
fresh-checkout policy in the CLI contract unless the user requested an
immutable revision. Verify the official remote and resolved full SHA, then
create the task branch. A new clone does not carry another checkout's
uncommitted changes; say so when a dirty or busy checkout prompted it.

## Prepare the CLI environment

In holoscan-applications, reuse an activated environment whose
`holoscan version --json` matches the checkout's `requirements.txt` pin.
Otherwise, with the user's agreement, create the repository's documented
environment; `.venv/` is Git-ignored:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Install `.github/requirements-ci.txt` instead when the hosted CTest tools
are needed. Never install into system Python, use `sudo`, or run
`holoscan setup` to satisfy this step. Creating an application needs the
CLI's `create` extra and its packaged application template; when the
environment's CLI lacks either, use the isolated creation command below and
keep the pinned CLI for everything else. Change the pin only with
authorization, together with the metadata hook's matching pin.

A standalone application has no CLI pin. Record the CLI version you use in
the application's README. For example, in a virtual environment beside the
application (verified with CLI 5.1.0 on Python 3.12):

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install 'holoscan-cli[create]'
```

Prefixing each command with `uvx --from 'holoscan-cli[create]'` also works;
without the `create` extra, the creation preview succeeds but the real
creation fails. That environment has no pip, so it cannot install lint tools.

## Define inputs and evidence

Confirm:

- application type, language, platform, GPU/driver/SDK, and display/device
  requirements;
- input origin, license or use terms, relevant hashes, and redistribution
  limits;
- finite success condition and machine-readable, visual, or recorded evidence;
- performance question and measurement boundary when benchmarking;
- accuracy, clinical, safety, regulatory, and performance claims that are not
  supported.

Keep public reproducible inputs under the checkout's `data/` only when
`git check-ignore -v` proves the exact target is ignored. Prepare them with
the application's own script, which downloads pinned assets once, and
document their version, terms, and expected hashes in the README and
metadata; an application never downloads or converts data at runtime. Keep
private, sensitive, restricted, shared, or irreplaceable input outside the
project.

For external input:

- use distinct canonical input and output directories outside the project;
- mount output with `--add-volume`, which is writable at
  `/workspace/volumes/<basename>`, and input read-only with
  `--docker-opts='-v <input-dir>:/workspace/volumes/<name>:ro'`; never mount
  `/`, the home directory, or the whole workspace;
- stage to simple shell-safe paths if an option cannot represent the
  originals unambiguously, and pass container paths in run arguments;
- record the exact Docker options supplied, because dry runs hide their
  values, and inspect the previewed devices, capabilities, IPC, display,
  network, and output paths before execution;
- use a finite headless mode and the narrowest runtime exposure possible.

The default container launch shares host networking and IPC, mounts `/dev`,
and adds `CAP_SYS_PTRACE`; a read-only mount is not a complete sandbox. Stop
or use a disposable approved environment when residual exposure exceeds the
user's authorization. A `--local` run reads host paths directly; pass only
the input and output paths the application needs.

## Establish the baseline

In holoscan-applications, read the root `README.md`, `CONTRIBUTING.md`,
`docs/ci.md`, and `SECURITY.md`; for a standalone application, its generated
`README.md`. Read the selected application's README, `metadata.json`, CMake,
and source. Capture, omitting the Git commands outside a Git project:

```bash
git rev-parse HEAD
git status --short --branch
holoscan version --json
holoscan env-info --json
holoscan env-check --json
holoscan status --json
holoscan list --json
```

Review environment output before sharing it. `env-check --json` exits nonzero
when any capability check fails; preserve and parse the document, but stop the
application workflow only when the failed GPU, Docker, display, device, or
other capability is required by the selected project's documentation or the
requested proof. Compare the reported SDK with the application's
`holoscan_sdk` range; the CLI's default local SDK can be older than the
application requires.

## Select local patterns

In holoscan-applications, start from the convention example named in
`CONTRIBUTING.md` and inspect the closest other applications in the checkout
for:

- the graph, domain, input, tensor, and operator contract;
- metadata modes, CMake language scopes, tests, and data preparation;
- visualization, recording, or benchmark instrumentation when needed.

For a standalone application, start from the generated application and its
README's guidance for growing it. Verify source, README, metadata, tests, and
data/license handling rather than trusting rankings. Record the selected paths
and exact patterns to adapt. Applications own their operators; use SDK
operators or an installed Holoscan Module rather than copying operator code
between applications.

## Create or port an application

`holoscan create` without `--template` generates a standalone Module
repository named `holoscan-<name>/` under the current directory; never use it
for an application. Use the packaged application template, previewing first
with identical arguments (verified with CLI 5.1.0):

```bash
holoscan create <app> --template application --language <cpp-or-python> \
  --interactive false --context description="<description>" \
  --context full_name="<author>" --context affiliation="<affiliation>" \
  --context holoscan_version=<sdk-floor> --dryrun
```

Then run the same command without `--dryrun`. The template lowercases the
name and turns spaces and hyphens into underscores; the result must be
`snake_case`. Only the real creation rejects invalid or reserved names and SDK
minimums below 5.0.0. The generated application has `default` and finite `ci`
modes that print a verdict, CTest tests, and a README; replace its example
pipeline with the requested one.

In holoscan-applications, run the command from the checkout root. When the
checkout's CLI lacks the `create` extra or the packaged application template,
run only this creation through
`uvx --from 'holoscan-cli[create]' holoscan create ...` with the same
arguments. Created with 5.1.0 in a checkout pinned to 5.0.0, the application
passed the repository's metadata checks; recheck them. The template creates
`applications/<app>/`, and `--language cpp python` creates both
implementations. Because `applications/CMakeLists.txt` lists sorted one-line
registrations, it inserts `add_holoscan_application(<app>)` in sorted
position, as `CONTRIBUTING.md` requires; confirm the line with `git diff`.
Complete the application following `CONTRIBUTING.md` and the convention
example:

- `applications/<name>/metadata.json`, valid against the application schema,
  with language, SDK range and tested versions, platforms, tags, data
  requirements, `default_mode`, and `modes`. A mode's `run.command` starts in
  the application's build directory by default (for example `./<name>`) and
  can use the CLI path placeholders that existing metadata shows;
  `build.cmake_options` holds mode-specific options.
- A finite, headless, noninteractive `ci` mode when possible. It may need the
  SDK and GPU but not external data, attached devices, a display, or external
  services.
- `README.md` covering SDK versions, platforms, hardware, dependencies, data
  preparation and model/dataset terms, modes, tests, and any
  security-sensitive steps.
- A top-level `CMakeLists.txt` that registers SDK-free tests under
  `BUILD_TESTING` outside language scopes and guards language subdirectories
  with the language options that the root `CMakeLists.txt` defines and
  `--language` sets, as the convention example does.
- Language subdirectories that find the SDK with
  `find_package(holoscan <version> REQUIRED CONFIG COMPONENTS ...)` and honor
  `HOLOSCAN_SDK_ROOT` as the example does.
- `tests/` registered through CTest, plus any data-preparation script.

New and changed source, CMake, and Dockerfile files need an Apache-2.0 SPDX
identifier and a copyright notice that includes the current year. Check
discovery and metadata with the pinned CLI:

```bash
holoscan list --json
holoscan modes <app> --language <cpp-or-python> --json
python .github/scripts/validate_metadata.py applications/<app>/metadata.json
```

For a standalone application, run the command from the parent directory with
the recorded CLI version and one language; the template creates `<app>/`
there, with no `Dockerfile`, Git repository, or CLI pin. Run later commands
from `<app>/`. Initialize Git when the application gets its own repository,
and keep the same metadata, README, finite-mode, and test expectations. Add a
`Dockerfile` only when the application needs container execution: start from
the selected SDK development image and install the recorded CLI version,
because container commands run `holoscan` again inside the image.

To port an existing application, re-create it with the template, bring its
application-specific operators into it or depend on an installed Holoscan
Module, update code to the SDK version its metadata declares, make data
preparation explicit, and use `holoscan` commands. Do not copy another
repository's launcher scripts, shared operators, or CMake macros. Reusable
operators and Modules belong in independent repositories.

In holoscan-applications, ask before changing shared files: the root
`CMakeLists.txt`, `cmake/`, `Dockerfile`, `requirements.txt`,
`.pre-commit-config.yaml`, `.github/`, or another application.

## Implement and prove the app

Use top-level `run` or `modes`, never both; define a default when multiple
modes exist. Give automated modes a finite frame/message count and nonzero
exit on mismatch. Count at the acceptance boundary and emit a final verdict
containing mode, expected and observed counts, artifact paths, and pass/fail
state. Document graph ports, tensor names/shapes/types/memory domains, CUDA
streams, resources, scheduling conditions, and termination. Keep data, models,
engines, recordings, build/install output, and generated evidence out of Git.

Container commands need `HOLOSCAN_CLI_BASE_IMAGE` or `--base-img` set to a
development image matching the application's SDK, architecture, and
dependencies, and a `Dockerfile`. `--local` commands need a compatible SDK:
set `HOLOSCAN_SDK_ROOT` or `--local-sdk-root`, or rely on the default search,
which tries `/usr` (the SDK 5 Debian layout) before `/opt/nvidia/holoscan`
without comparing versions. A standalone application without a `Dockerfile`
uses `--local`; its container commands would search parent directories and
could build from an unrelated `Dockerfile`. Preview and run matching
explicit-language commands, adding `--local` where it applies:

```bash
holoscan build <app> <mode> --language <cpp-or-python> --dryrun --verbose
holoscan build <app> <mode> --language <cpp-or-python> --verbose
holoscan run <app> <mode> --language <cpp-or-python> --dryrun --verbose
holoscan run <app> <mode> --language <cpp-or-python> --verbose
holoscan test <app> --language <cpp-or-python> --dryrun --verbose
holoscan test <app> --language <cpp-or-python> --verbose
```

Run the shortest finite smoke mode first, normally `ci`. Inspect representative
frames or a short clip for visual/recording modes; exit zero alone proves
neither pixels nor encoding. In container mode, data and recording paths in
run arguments and test options are container paths.

After a full proof, reuse an unchanged image with `--no-docker-build`. Use
`--no-local-build` only after a matching build. Rebuild the image after
`Dockerfile`, base image, or CLI pin changes.

In holoscan-applications, then run the repository checks used by hosted CI,
which need no SDK or GPU: `python .github/scripts/holoscan_ci.py` and the
SDK-free `holoscan test` command that `docs/ci.md` lists, which turns off both
language scopes. The driver dry-runs `holoscan run <app> ci` for each
application with a `ci` mode and `holoscan test` for every application, and
the test command runs the SDK-free tests. Hosted CI also lints, tests the
repository scripts, validates workflows, builds the tooling image, and checks
links, but none of it compiles C++/CUDA, runs inference, or proves that an
application builds or runs. With the SDK present, also run
`holoscan run <app> ci --local` when the application defines a `ci` mode,
and `holoscan test <app> --local --no-xvfb`, each with the application's
documented options. A standalone application has no repository CI driver;
its finite `ci` mode, or a documented finite acceptance check when it
declares no `ci` mode, and its tests are its checks.

## Review

Run focused tests, `git diff --check`, and final status. Root `holoscan lint`
runs every pre-commit hook with `--all-files`, including formatters and the
copyright, metadata, and internal-reference checks, but only on tracked
files, so it skips a new, untracked application. First run
`holoscan lint applications/<app>`, which also checks untracked, unignored
files under that path without staging them, and inspect every change. Then,
in a clean holoscan-applications checkout, run the full `holoscan lint`; in
an explicitly selected dirty checkout, keep lint scoped to task paths. When a
commit is requested, apply the exact candidate change, new files included, to
a clean disposable checkout at the same revision and stage it, for example
with `git apply --index`, then run the full `holoscan lint` there. If it
changes files, bring its fixes to the requested paths back into the
candidate, confirm unrelated paths are unchanged rather than auto-fixing the
user's other work, rerun the focused tests, and validate the updated
candidate the same way once more; if that run fails or changes files again,
stop and report the remaining diff. Commits need a DCO
`Signed-off-by` trailer (`git commit -s`). A pull request reports the SDK
version, platform and hardware, exact test commands and results, and tests
not run.

A standalone application has lint only when it adds a
`.pre-commit-config.yaml`; without one, `holoscan lint` warns and exits zero,
so report lint as not configured. For benchmark work, also restore source,
rebuild normally, and rerun the finite smoke case. Do not commit or push
unless requested.
