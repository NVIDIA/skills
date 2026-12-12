# Module consumers and packaging

In a standalone module, run `holoscan` from its activated environment or as
`uv run --only-group dev holoscan`. A consuming application uses the module's
installed package; in holoscan-applications, run `holoscan` from that
checkout's root.

## Declare the dependency

A module declares dependencies under `module.dependencies[]`, and an
application can declare modules under `application.dependencies.modules[]`.
Each entry names the dependency exactly as the producer's
`metadata.json:module.name`, declares `provides_operators`, and, for external
source, supplies `source.git_url` plus an immutable 40-character commit SHA in
`source.ref`; tags and branches are rejected. The CLI parses these entries on
every build and run, including dry runs, and fails on one without that
source, while metadata schema validation does not check them. Validate
against current schemas and real targets. A CMake consumer of an installed
module uses `find_package(holoscan-<name> CONFIG REQUIRED)` and links the
aggregate `holoscan::<module_slug>` target or an individual operator target.

During `build` and `run`, the CLI turns declared source dependencies into
`external_operators_manifest.cmake` in the build directory and honors a
`HOLOSCAN_CLI_LOCAL_<SANITIZED_MODULE_NAME>` source override there. Derive the
key from the dependency's `name`: replace non-alphanumeric runs with `_`, trim
leading/trailing underscores, and uppercase, so `holoscan-my-module` becomes
`HOLOSCAN_CLI_LOCAL_HOLOSCAN_MY_MODULE`. Only a consuming root
`CMakeLists.txt` that includes that manifest fetches and builds the module.

## Consume from an application in holoscan-applications

holoscan-applications' root `CMakeLists.txt` does not include the manifest, so
neither a declared dependency nor a local override fetches or builds the
module there. Do not add FetchContent or change the shared root CMake without
maintainer agreement. Prove consumption from an installed package built
against the same SDK and image family as the application:

1. Create an empty task-owned prefix directory and install the module into it
   from the exact producer build directory, in the environment that produced
   the build. A `--local` build installs on
   the host. A default container build records container paths, so install it
   inside the module's development container with the prefix mounted, after
   previewing the launch:

   ```bash
   uv run --only-group dev holoscan run-container --add-volume <task-owned-prefix> --dryrun --verbose -- \
     'cmake --install <container-build-dir> --prefix /workspace/volumes/<prefix-name>'
   ```

   Alternatively, install the module's DEB in a disposable consumer image with
   approval.
2. In the application's own CMake, call
   `find_package(holoscan-<name> CONFIG REQUIRED)` and link
   `holoscan::<module_slug>` or an operator target. Record the dependency in
   the application's README, and in its metadata only as a complete source
   entry.
3. Point configure at the package without replacing the CLI's SDK prefix. In
   container mode, mount the prefix and pass its container path; keep preview
   and action identical except for `--dryrun`:

   ```bash
   holoscan run <consumer-app> <mode> --language cpp \
     --add-volume <task-owned-prefix> \
     --configure-args='-Dholoscan-<name>_DIR=/workspace/volumes/<prefix-name>/lib/cmake/holoscan-<name>' \
     --dryrun --verbose
   ```

   Dry runs hide CMake option values. In the real run, confirm from configure
   output that the package resolved from the mounted prefix, then require a
   finite consumer result.
4. Remove the task-owned prefix afterwards with the guaranteed cleanup below.

## Python consumer

A module created by CLI 5.1.0 with `--language cpp python` or `python` is
imported as `holoscan.<module_slug>`, implemented by the
`holoscan_<module_slug>` package. Its build tree and wheel carry a
`holoscan.modules` entry point that maps that name to the package; a
`cpp python` build writes it with the SDK's
`holoscan_install_python_module_metadata()`, available since SDK 5.0.0. A
5.0.0-created module with bindings exposes `holoscan_<module_slug>` directly
and has no such metadata.

Build first, then prove Python consumption in one recorded way:

- **Development registration (verified with CLI 5.1.0).** Preview and run
  `holoscan install <module> --dev`. It builds the module if needed and
  registers the build's `python/lib` with a `holoscan-<name>-dev.pth` file in
  the site-packages of the Python that runs the CLI, and prints that path.
  With `--local`, that is the CLI's own environment: its virtual environment,
  or the user site outside one; under `uv run`, the module's environment, not
  the consumer's. Run it with the consumer's Python, which also needs the
  SDK's Python package. By default it runs in a temporary development
  container, and the registration outlasts that container only when it lands
  under the mounted module root, as a user site in `<root>/.local/` does.
  `--build-dir` selects the build; otherwise the most recently modified one
  is used. The real action rejects a C++-only or 5.0.0-created module,
  although its preview still announces a registration, and rejects an
  installed copy of the package that would shadow the build. It proves the
  build tree, not an installed artifact.
- **Installed component.** Install the module's Python CMake component,
  `holoscan-<module_slug>-python_libs` (5.0.0: `holoscan-<name>-python`),
  from the exact build directory into a fresh task-owned prefix:

  ```bash
  cmake --install <exact-build-dir> --component holoscan-<module_slug>-python_libs --prefix <task-owned-prefix>
  ```

  The DEB leaves it out because packaging turns the bindings off. A plain
  `cmake --install` of a 5.1.0 bindings build also installs it, while a
  5.0.0-created module excludes it from the default install. Run the install
  in the environment that produced the build, as for the C++ consumer above.
  The package lands in the prefix's `lib/pythonX.Y/site-packages`
  (`CMAKE_INSTALL_LIBDIR` replaces `lib` for bindings), which no interpreter
  searches by default, so run the consumer in a subprocess whose `PYTHONPATH`
  adds exactly the `site-packages` directory that the install reported.
- **Wheel.** Install the packaged wheel into a fresh virtual environment, as
  described under the clean consumer proof below.

Before the consumer attempt, record the interpreter executable, the exact build
directory, the location options, the `HOLOSCAN_CLI_BUILD_LOCAL` value, and the
registration or prefix; confirm a prefix is absent or empty and is not shared
with other work. In a standalone Module, `install --dev` registers in the
development container unless `--local` or a true `HOLOSCAN_CLI_BUILD_LOCAL` in
the environment selects the Python that runs the CLI, or `--site-dir` selects a
directory. It replaces an existing registration of the module, and its output
reports only the new one; removal deletes the module's registration by name,
whatever build it points to, so an existing one cannot be restored. Register
only in a task-owned environment that no other work uses until cleanup ends,
after confirming that the site-packages this location selects has neither
`holoscan-<name>-dev.pth` nor a legacy `holoscan_<module_slug>_dev.py`; if
either exists, or the environment is shared, leave it and prove the installed
component or the wheel instead. Record the paths that `install --dev` or
`cmake --install` reports, and the resolved file of the imported package.

Use a `finally` block or equivalent guaranteed cleanup path around the consumer
attempt, even if the consumer failed. Remove only a development registration
that this task created, with `holoscan install <module> --dev --uninstall` in
the registration's location: the same location options, for example `--local`
for host Python, and the same `HOLOSCAN_CLI_BUILD_LOCAL` value. Otherwise
removal can run in another location, such as the development container, and
leave the registration in place. Always name the module: without a name, as in
the removal hint that the CLI prints, it removes every Holoscan development
registration in that environment. Then confirm in a new Python process that the
import no longer resolves to the build. Remove only the task-owned prefix.
Cleanup succeeds only when removal returns zero and the registration or prefix
no longer exists; verify a prefix with `Path.exists()` or an equivalent
filesystem check. A successful removal of a different path is not proof.

On a removal failure or a remaining registration or prefix, stop
consumer/package work and report the interpreter, the registration or prefix
and its state, and the error in a redacted local handoff. Do not add
privileges or delete unrelated files. Route the failure to
`holoscan-app-debug-build-run` if available. If it is unavailable, end with
cleanup incomplete and the affected environment unsuitable for further
validation; do not claim restoration. A task-owned disposable environment can
be discarded under the existing cleanup authorization, but a shared
environment requires the owner's repair decision.

## Package and inspect

Package only after producer and consumer behavior is proved:

```bash
uv run --only-group dev holoscan package <module> --pkg-generator DEB,WHEEL --dryrun --verbose
uv run --only-group dev holoscan package <module> --pkg-generator DEB,WHEEL --verbose
```

Request only the formats the module builds; `DEB` is the default. A 5.1.0
`cpp` module builds a DEB, `cpp python` a DEB and a wheel, and `python` only a
wheel. A 5.0.0-created module builds only a DEB.

- The DEB contains the C++ operators, installs under `/usr` when built against
  SDK 5, declares `holoscan (>= <minimum-sdk-version>)`, and excludes the
  Python bindings.
- `WHEEL` runs `python -m build --wheel` with scikit-build-core into
  `<build-parent>/dist` and needs the Python `build` package in the
  environment that runs `package`: inside the image in container mode. The
  generated development group and `Dockerfile` do not install it, and only
  the real action checks, so confirm it is present first and add it only with
  the user's agreement. The wheel
  requires Python 3.12 or later, depends on
  `holoscan-core-cu13>=<minimum-sdk-version>`, and declares the
  `holoscan.modules` entry point; a `cpp python` wheel targets the CPython
  3.12 stable ABI.
- CLI 5.1.0 adds `--configure-args` to `package`. It and the `CMAKE_ARGS`
  environment variable reach every generator, `CMAKE_ARGS` first, so a later
  value for the same option wins. Container mode forwards `--configure-args`;
  pass `--forward-env CMAKE_ARGS` to use a host `CMAKE_ARGS`. The preview
  hides these values.

The package dry run does not create package directories. `package` honors the
explicit `<module>` argument. When a CPack generator such as `DEB` is
requested, a real action fails if that module produces no CPack
configuration; `WHEEL` alone skips CPack and builds from the module's
`pyproject.toml`. Record actual artifact paths from the action. Inspect wheel
file lists and `*.dist-info/METADATA`; compare name, version, dependencies,
entry points, and namespace with module metadata. Inspect `dpkg-deb --info`
and `--contents`; compare package identity, dependencies, and payload paths.

## Clean consumer proof

Install every requested format in a separate disposable consumer inside a
SDK-equipped test environment. Import/link the declared namespace and run a finite
demo or minimal smoke. If platform, policy, dependency, or privilege prevents
this, mark that format unverified; package exit zero is insufficient.
Installing a DEB changes the package database; obtain approval before doing so
outside a disposable consumer.

For a wheel, use a fresh virtual environment with Python 3.12 or later on a
host with glibc 2.39 or newer, so pip can install `holoscan-core-cu13`.
Install the wheel file itself, import `holoscan.<module_slug>` from a neutral
directory, and confirm the imported package resolves inside that
environment.

For DEB, first inspect `dpkg-deb --info` and check each dependency with
`dpkg-query` in the clean consumer. The packaged template declares
`holoscan (>= <minimum-sdk-version>)`, the Debian alias of `holoscan-cuda-13`
on SDK 5.0 platforms. An SDK container or Python wheel can provide working
Holoscan libraries without registering that Debian package; SDK 4.6.0's CUDA 13
image exhibits this distinction. `dpkg -i` then leaves the module
unconfigured. Use a consumer with the actual declared SDK Debian dependency
installed, or report DEB installation unverified. Do not force dependencies,
fabricate a provider package, or equate archive extraction with a successful
package installation.

Prefer an artifact-only environment. For a subprocess-based consumer, use a
neutral working directory such as `/tmp` and a process-local environment with
user-site packages disabled and only documented SDK paths on `PYTHONPATH`,
plus, for an installed component, the prefix's reported `site-packages`
directory. Producer checkout/build paths and local-module overrides must be
absent from that subprocess environment. Keep the parent environment, skill
files, and repository configuration unchanged. Record the imported module's
resolved file: it must belong to the fresh artifact, not the producer
checkout, `/workspace`, or a build tree.

Reconcile `binary_packages.install_commands` with what worked. Do not upload to
PyPI, Debian repositories, releases, or registries without authorization and a
redistribution review.

## Review validation

Rerun focused producer tests and clean consumer smoke. Run `git diff --check`,
inspect the complete diff/status, and ensure packages, install prefixes, and
build trees are not staged.

Use each repository's own lint workflow: the generated module's guidance, and
`holoscan lint` plus DCO sign-off for a consumer in holoscan-applications,
where root lint checks tracked files only, so lint a new consumer application
with `holoscan lint applications/<app>`. In a dirty checkout, scope
auto-fixing lint to task paths and validate an exact requested commit, with
new files staged, using the required full lint in a clean disposable checkout.
If it changes files, apply those fixes to the candidate, rerun the affected
checks, and validate the updated candidate once more; if that run fails or
changes files again, stop and report the remaining diff. Preview supported
lint commands, inspect auto-fixes, and do not commit, push, publish, or
release unless requested.
