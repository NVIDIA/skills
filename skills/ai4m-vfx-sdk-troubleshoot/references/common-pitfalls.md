# Common errors: symptom, possible cause, suggested fix

Search this file for the most distinctive words of the error. A row gives a possible cause, not a diagnosis: confirm it
on the user's release with a read-only check and the sources in `sources-of-truth.md` before applying the fix. Within each
stage, the most common errors come first.

Two rules for every error:
- The `[E]` lines above `Error:` usually name the real cause, often with the valid values; `Error:` is only the status
  description.
- Diagnose from the printed text and the status-code name, not the exit-code number: samples return either an app code
  or the SDK status, and which one differs by app.

## Any stage

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| Exit code 127 in Git Bash on Windows | Git Bash shows every negative exit code as 127, the same code as a missing DLL | Re-run in PowerShell or cmd to see the real code |
| `Unknown flag ignored: "<flag>"` | A misspelled or unsupported option; some apps skip unknown options silently | Fix the option from `--help` before anything else |
| A full-size download that won't extract, or a large video with `moov atom not found` | A time limit killed the command (an agent or CI shell, or `timeout` with exit 124) | Delete the partial file and re-run the step to completion |

## Download and install

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| `'charmap' codec can't encode character` from an `ngc` command (Windows) | The NGC CLI's progress spinner can't print when its output is captured | Add `--format_type json`; `PYTHONUTF8` doesn't help |
| An NGC authentication error from the feature install script | The key is unset in this shell, so the script uses the NGC CLI's saved, possibly old, key; `sudo` drops the variable | The user renews the key in the NGC web UI and sets it in their own shell |
| `No models found ... (this is normal for some features)` | Some features have no model files of their own | None needed; it is not an error |
| Features installed, but CMake doesn't see them | They went into a different SDK copy from the one in `CMakeCache.txt` | Compare the SDK root in `CMakeCache.txt` with where the features went |
| An app skipped whose feature isn't in the install script's list | The samples include apps for features this SDK doesn't offer | Expected with this SDK; say so |
| `Permission denied (publickey)` when cloning the samples | The clone uses SSH | Clone over HTTPS |

## Configure and build

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| Configure and build exit 0, but an app's executable is missing | A missing feature skips the app with only a warning (`Skipping`, `is not available`) | Search the configure output for those words; list the executables produced |
| `REQUIRED FEATURE: <name> VERSION: <ver> is not available.` although the feature is installed; often every app is skipped | The samples and the SDK are from different releases; the message shows the version the samples **require** | Compare the pins with the installed feature headers under the samples' version-check rule; fixes below |
| A bundled video won't open, or an OpenCV DLL "is not designed to run on Windows" | Git LFS pointer files (a ZIP download, or a clone without Git LFS) | `git lfs install`, `git lfs pull`, then rebuild with `--clean-first`: the copies next to each app stay pointers until then |
| `MSB1008: Only one project can be specified` or `Switch: M:/` | Git Bash turns `/m` into a path | `cmake --build <build> --config Release --parallel`, or use PowerShell or cmd |
| `VFXSDK not found` | CMake reads the `VFXSDK_ROOT` cache variable, not an environment variable; or a stale cached value | Pass `-DVFXSDK_ROOT=<path>`; use a fresh build folder if it persists (ask before deleting the old one) |
| An app skipped although "its" feature is installed | Its `CMakeLists.txt` pins another feature, or the folder builds several apps and stops at the first missing feature | Read that folder's `CMakeLists.txt` |
| `Invalid feature. Header not matching feature name: <folder>` | A stray folder (a backup or half-extracted copy) in `<VFXSDK_ROOT>/features/` | Move it out, with approval |
| A CMake deprecation warning about older CMake versions | The samples declare an old minimum | None needed; it is harmless |

Fixes for the release mismatch, in order: check out the samples release that matches the installed SDK; install the
required feature version (ai4m-vfx-sdk-setup); edit the pin only if the user asks (unsupported, and it may not compile).

## Start-up and model load

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| "`<name>.dll` was not found"; PowerShell or cmd print nothing (exit `0xC0000135`); Git Bash prints `error while loading shared libraries` | The executable was started directly. The samples don't copy the SDK, feature and OpenCV DLLs; the wrapper adds their folders to PATH | Run through the wrapper, or put the wrapper's PATH first for that one process |
| `[E] Loading TRTModel failed`, `Error loading the model`, then `NVCV_ERR_FILE` | Some effects need the model folder passed, and apps set it only when the option is given; a wrong folder fails the same way | Pass the model folder the wrapper passes, quoted |
| A wrapper that used to work now fails | The SDK or the samples moved, so the wrapper's paths are stale | Reconfigure and rebuild |
| `NVCV_ERR_LIBRARY`, `NVCV_ERR_TRT_*` or an entry-point error (Windows) | Another CUDA, TensorRT or cuDNN copy earlier on PATH loads instead of the SDK's own | Run `where <dll>` in that window; run through the wrapper |
| Model, configuration or TensorRT errors at load, with the model folder correct | Models installed for another GPU or copied from another machine, or another GPU runs the app | Check which GPU runs it; reinstall the features for this GPU (ai4m-vfx-sdk-setup) |
| `NVCV_ERR_UNSUPPORTEDDRIVER`, `NVCV_ERR_UNSUPPORTEDGPU` or `NVCV_ERR_CUDA_DRIVER`, or `nvidia-smi` shows no GPU | The driver is below the release's minimum, the GPU or deployment isn't supported, or a hybrid laptop runs the app on its integrated GPU | Compare with the requirements page (`sources-of-truth.md`). The user updates the driver from NVIDIA's official downloads; an unsupported GPU has no software fix |

## Arguments and inputs

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| `[E] Failed to load library: ...` then `NVCV_ERR_UNIMPLEMENTED` from a multi-effect app, or a crash | The effect-selection argument is missing; it is not an install problem | Pass an effect name `--help` lists; don't reinstall |
| `[E] Invalid ...`, or a size or ratio error | The value breaks a rule the `[E]` line names | Use a value it lists; the app README lists the supported sizes and ratios |

## Output

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| `Cannot open "<file>" for video writing` and a 0-byte output (Windows) | The video writer refuses a high frame rate (input rate × multiplier) or resolution (such as 4K) | Lower the frame rate (target-frame-rate option, `--help`) or the resolution, or use the FFmpeg output the app README describes |
| An empty output after a later failure | The app opens the output before the effect loads | Delete empty outputs this session made, then retry |
| `Filters only target H264 videos, not <fourcc>` | Informational; processing continues | None needed; if the run fails, the next `Error:` line is the real failure |
| The runner reports success, but there is no final file | An optional packaging step soft-skipped (for example, `ffmpeg` is missing) | Read the script's exit codes in its header |
| A codec still can't be read after installing `ffmpeg.exe` | OpenCV needs its own FFmpeg backend file | Follow the app README |
| The run never ends, waiting for a key | A webcam or preview wrapper | Don't run it unattended; use file input and an output file |

## Sample-app defects

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| Exit code 0 or "created successfully", but no usable output | A status not stored before a bail-out, a wrapper that tests only positive codes, or a folded soft-skip | Validate the output; exit code 0 alone proves nothing |
| An option does nothing | The variable it sets never reaches the SDK (follow it in the parser) | Use another option or app, and tell the user |
| Output a few pixels off when only a height is given | The app derives the width with integer truncation | Pass an exact width × height |
| Output names mangled | The name has no `%` index field | Add one, for example `out_%02u.png` |
| README, `--help` and the parser disagree | A samples defect | The parser decides; tell the user about the mismatch |

## Performance

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| Low FPS with low GPU utilization | The samples decode and encode video on the CPU with OpenCV; a preview window and pageable memory add to it | Measure first; then the pinned-memory option (`--help`), no preview, a Release build, one change at a time |
| Out of GPU memory (`NVCV_ERR_CUDA_MEMORY`) | Other GPU programs, resolution, quality mode or batch size | Close other GPU programs, or lower the settings |
| Slow first load on Windows on Arm, or every load slow | Models are optimized and cached on first load; slow every time means the cache isn't writable or is off | Point the cache options (`--help`) at a writable folder |

## Triton

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| `Error connecting to the server at <address>.` | The server isn't running, or the address, port or container port mapping is wrong | Check the process or container, the port, readiness and the address; starting the server belongs to ai4m-vfx-sdk-setup or the user |
| `Error creating the <Effect> feature on the server at <address>.` | The model isn't `READY` (the server's start-up log says why), a wrong effect name, or a release mismatch | Read the start-up log; take the effect name from `--help`; use the same release for client and server |
| Failures with the default transport and a remote server | CUDA shared memory works only on the same machine and GPU | Use the network option |
