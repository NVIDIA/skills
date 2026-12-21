# Build Failures

Build failures of the Aerial SDK (cuBB) and their fixes. Paths are relative to
the repository root. Verified against release 26-3.

## nvcc out of memory

**Symptom.** The build stops with `nvcc fatal: out of memory` or the compiler
process is killed (`cicc` or `ptxas` killed by the OOM killer).

**Cause.** Each `nvcc` job needs several GB of RAM. The default parallel
level (for example `-j32`) exceeds the host RAM.

**Fix.**

1. Check free memory: `free -g`.
2. Rebuild with a lower parallel level. Use `-j8` or less on hosts with
   64 GB RAM.

   ```bash
   BUILD_JOBS=8 ./testBenches/phase4_test_scripts/build_aerial_sdk.sh --preset perf
   ```

For a build intended for one GPU architecture, the helper also accepts
`--cuda-archs`. For example, on a target that supports SM 120:

```bash
BUILD_JOBS=8 ./testBenches/phase4_test_scripts/build_aerial_sdk.sh --preset perf --cuda-archs 120-real
```

Choose architectures for the deployment GPUs, not just the build host.
`120-real` requests SM 120 machine code without a PTX fallback. Keep the
default architecture set when the build must serve other GPU targets.
This narrows compilation targets; it is not a measured memory or speed guarantee.

**Verify.** The build completes without an OOM message.

**Source.** `testBenches/phase4_test_scripts/build_aerial_sdk.sh` (BUILD_JOBS, --cuda-archs); `cmake/JobPools.cmake` (per-file compile memory). The `-j8` guidance for 64 GB hosts is field experience.

## Could not find preset

**Symptom.** CMake reports `Could not find preset` or an unknown preset name.

**Cause.** Two preset systems exist. The helper script
`testBenches/phase4_test_scripts/build_aerial_sdk.sh` takes short names.
Raw CMake takes the full preset names from `CMakePresets.json`. Mixing the
two vocabularies causes this error.

**Fix.**

- For the helper script, check its `--help` and `valid_presets` definition in
  `testBenches/phase4_test_scripts/build_aerial_sdk.sh`. Its profile names
  differ from the configure presets in `CMakePresets.json`.
- For raw CMake, list the configure presets defined in `CMakePresets.json`:

  ```bash
  cmake --list-presets
  ```

**Verify.** CMake configures without a preset error.

**Source.** `testBenches/phase4_test_scripts/build_aerial_sdk.sh` (valid_presets), `CMakePresets.json`.


## Git worktree not mounted in the container

**Symptom.** Inside the build container, the repository directory is empty
or missing. Git commands fail with `not a git repository`.

**Cause.** `run_aerial.sh` mounts only the repository root. A worktree
outside the repository root is not visible inside the container. A worktree
inside the root is visible, but its `.git` file records an absolute host path
that does not exist in the container.

**Fix.** Build from the main checkout.

**Verify.** `git status` works inside the container.

**Source.** `cuPHY-CP/container/run_aerial.sh` mount behavior; the git worktree `.git` file format.
