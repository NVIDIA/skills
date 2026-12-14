# Holoscan CLI configuration

Use this reference for Holoscan CLI configuration in a holoscan-applications
checkout, a standalone Holoscan Module repository, or a standalone
application; it was verified with CLI 5.1.0. Inspect the selected CLI's help,
`version --json`, and
`env-info --json` before applying version-sensitive options. Preview mutating
commands with the flags supported by that command, then keep the same
effect-bearing arguments for the real invocation.

## Documentation and runtime authority

Use the CLI-owned [quick start](https://github.com/nvidia-holoscan/holoscan-cli/blob/main/README.md),
[command reference](https://github.com/nvidia-holoscan/holoscan-cli/blob/main/CLI_REFERENCE.md),
and [configuration guide](https://github.com/nvidia-holoscan/holoscan-cli/blob/main/CONFIGURATION.md).
Match version-sensitive details to the selected build's help and installed
package source. The CLI repository's `AGENTS.md` and `CONTRIBUTING.md` guide
contributions to that repository. holoscan-applications documents its
repository workflow in `README.md`, `CONTRIBUTING.md`, and `docs/ci.md`;
generated modules follow their own `README.md`, `DEVELOPER.md`, and
`AGENTS.md`, and generated applications their own `README.md`.

## Python and CLI version

The commands were verified with Python 3.12. The `5.0.0` and `5.1.0` wheels
declare `>=3.11,<3.15` and are published on PyPI and NVIDIA's package index.
The older published `5.0.0a1` wheel declares `<3.14`; a newer release does
not change an existing wheel or a project's CLI pin. To keep an explicitly
requested older pin, select a compatible interpreter for that invocation. To
move a project to a newer CLI, update its pins together with authorization:
in holoscan-applications, the `requirements.txt` pin and the metadata hook's
matching pin in `.pre-commit-config.yaml`; in a generated module, its
requirements, development-group, and pre-commit pins. Python bindings and
Python modules need Python 3.12 or later. Do not use
`--ignore-requires-python` or add a project-wide Python pin by default. CLI
interpreter support does not establish SDK, CUDA, native extension, or module
compatibility; validate those independently.

In holoscan-applications, install `requirements.txt` into the activated
virtual environment that runs the CLI. It supplies `holoscan-cli`,
`pre-commit`, and `jsonschema`; the metadata lint hook installs its own pinned
copies in a pre-commit environment. `holoscan create` also needs the CLI's
`create` extra (cookiecutter). `.github/requirements-ci.txt` adds the CMake
and Ninja used by hosted tests. A `uv tool` installation of the CLI has no pip
and none of these lint dependencies.

## Project configuration

- The CLI discovers the project root from nested directories: a
  holoscan-applications root contains `applications/<name>/metadata.json`, a
  module root contains the module's `metadata.json`, and a standalone
  application root contains the application's `metadata.json`. For an
  explicit root, put `--project-root /path/to/root` before the subcommand;
  `HOLOSCAN_CLI_ROOT` is the environment form. Dry runs report the root's
  source.
- Read identity, SDK range, Dockerfile, and dependencies from metadata.
- Shared settings live in `[tool.holoscan]` in the root `pyproject.toml`:
  `cuda`, `forward-env`, `docker-build-args`, `docker-run-args`,
  architecture-specific `base-images`, and the naming keys
  `container-prefix`, `repo-prefix`, and `workspace-name`. A Module root also
  accepts `ctest-script` and `search-paths`, which replaces the default
  project folders. The CLI rejects unknown keys. CLI 5.1.0 reads the shared
  keys at any project root and fails when a Module-only key is set elsewhere
  ("can be set only at a Module root"); CLI 5.0.0 reads the table only at a
  Module root. holoscan-applications sets no table; there, use command
  options or their environment forms (`--base-img` or
  `HOLOSCAN_CLI_BASE_IMAGE`, `--cuda` or `HOLOSCAN_CLI_DEFAULT_CUDA_VERSION`,
  `--ctest-script` or `HOLOSCAN_CLI_CTEST_SCRIPT`), and change shared
  configuration only with maintainer agreement.
- CUDA and CTest precedence is command, environment, project configuration,
  then defaults.
  Docker argument layers append in project, mode, environment, command order.
  `--build-with` replaces the mode operator list; `--configure-args` is
  repeatable and additive. Inspect `--dryrun --verbose` provenance.
- `--forward-env NAME` forwards a variable by name; it does not mount files
  or translate host paths. Store names, never secret values, in project config.
- CPU affinity/cgroup limits and supported SIPL assets are handled by the CLI;
  do not copy those mechanisms into a launcher.

## Base image and SDK selection

- Lifecycle commands use the development container unless `--local` is
  passed. SDK 5.x images and builds use CUDA 13 only.
- The container base image comes from `--base-img`, then
  `HOLOSCAN_CLI_BASE_IMAGE`, then `[tool.holoscan]` `base-images`, each used
  exactly as written, except that an untagged `HOLOSCAN_CLI_BASE_IMAGE`
  repository takes a tag derived from `HOLOSCAN_CLI_BASE_SDK_VERSION` or a
  Module's minimum SDK version. Without one, a container command stops with
  "No default Holoscan SDK base image is configured". In 5.1.0, a
  `base-images` table without the target architecture fails only the
  container commands that need that image. holoscan-applications sets none,
  and its `Dockerfile` intentionally has no default `BASE_IMAGE`. Choose a
  development image that matches the project's SDK, architecture, and
  dependencies; the CLI does not check that match.
- Select a native SDK with `--local-sdk-root` or `HOLOSCAN_SDK_ROOT`; 4.x
  CUDA-qualified and 5.x architecture-only layouts are recognized. Otherwise
  CLI 5.1.0 tries `/workspace/holoscan-sdk` only at a Module root for a local
  build inside a container, then an SDK under `/usr` (the SDK 5 Debian
  layout), then `/opt/nvidia/holoscan`; `HOLOSCAN_CLI_DEFAULT_HSDK_DIR`
  replaces those last two defaults. CLI 5.0.0 first tried a `holoscan-sdk`
  build inside or beside a standalone Module; 5.1.0 does not, so name that
  build explicitly.
  Dry runs name the selected SDK and its source. The CLI does not compare that
  SDK with the project's minimum version, so an SDK 4 installation at
  `/opt/nvidia/holoscan` fails at CMake configure for an SDK 5 project. SDK 5
  Debian packages do not include Python bindings; the SDK's Python packages,
  such as `holoscan-core-cu13`, need glibc 2.39 or newer. Do not change host
  SDK installations merely to repair discovery.
- Keep native and container build parents separate for build/package. Every
  `holoscan test` run of the bundled CTest driver empties and reuses its own
  test build directory, which the CLI build-parent override does not relocate.
  Inspect the selected driver and its cleanup scope before testing, especially
  when reusing a checkout.

## Templates and SDK floor

`holoscan create` uses the packaged Module template unless `--template` or
`HOLOSCAN_CLI_CREATE_TEMPLATE` selects another; `--template application`
selects the packaged application template in CLI 5.1.0. Both templates live
under `holoscan_cli/templates/` in the installed CLI. Choose the agreed SDK
minimum explicitly with `--context holoscan_version=<version>`; examples use
5.0.0. Each packaged template defaults to 5.0.0 and rejects older minimums
during generation; a `create --dryrun` preview skips the template's checks
(SDK minimum, names, reserved slugs, and license), which only the real
creation enforces. A configured base SDK version overrides the default, then
explicit context values take precedence, as implemented by the installed
`holoscan_cli/commands/create.py`. CLI 4.x releases scaffold for the SDK 4.x
API. Neither the default nor the CLI version establishes the project's SDK
contract.

The 5.1.0 Module template takes `--language cpp` (the default; C++ operators
and a DEB), `cpp python` (adds Python bindings imported as
`holoscan.<module_slug>` and a wheel), or `python` (Python-implemented
operators and a wheel only, with no C++ code or DEB). The 5.0.0 template
rejects `python` alone and generates neither Python-implemented operators nor
a wheel.

The application template takes one language, or `cpp python` only inside an
`applications/` folder; elsewhere that pair fails, even in a preview. It
lowercases the project argument and turns spaces and hyphens into
underscores for the directory and executable name, which must then be
`snake_case`, and accepts `description`, `full_name`, `affiliation`, and
`holoscan_version` context values. Each application gets `default` and
finite `ci` modes, CTest tests, and a README. In a project with an
`applications/` folder, including a Module, it creates
`applications/<app>/`. When `applications/CMakeLists.txt` exists, it
registers the application with the command that file already uses, or a
legacy default command when the file has no registration yet; replace that
with the project's own. The line goes in sorted position when the existing
registrations are sorted, one per line, and the file has no blocks such as
`if()` or `foreach()`; otherwise it is appended, as for a Module's multi-line
registrations. Without that file, the real creation registers nothing and
prints a next step to add the application to the project's CMake build, and
the preview shows no registration.
