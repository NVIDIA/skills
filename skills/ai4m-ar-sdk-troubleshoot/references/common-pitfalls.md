# Common errors: symptom, possible cause, suggested fix

Search this file for the most distinctive words of the error. A row gives a possible cause, not a diagnosis: confirm it
on the user's release with a read-only check and the sources in `sources-of-truth.md` before applying the fix. Within each
stage, the most common errors come first.

Two rules for every error:
- The `[E]` lines (stderr) usually name the real cause, often with the valid values; the first `ERROR:` line with a
  status description (most apps add `, line <n>`) is only the status, and the `ERROR:` lines after it are the app's
  own summaries.
- Diagnose from the printed text and the status-code name, not the exit-code number: samples return either an app code
  or the SDK status, and which one differs by app.

## Any stage

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| Exit code 127 in Git Bash on Windows | Git Bash shows large negative codes (loader failures and crashes) as 127, the same code as a missing DLL, and small negative SDK statuses modulo 256 | Re-run in PowerShell or cmd to see the real code |
| `Unknown flag ignored: "<flag>"` | A misspelled or unsupported option; some apps skip unknown options silently | Fix the option from `--help` before anything else |
| A full-size download that won't extract, or a large video with `moov atom not found` | A time limit killed the command (an agent or CI shell, or `timeout` with exit 124) | With approval, delete the partial file and re-run the step to completion |
| `The argument '<file>' to the -File parameter does not exist` (Git Bash on Windows) | Git Bash removed the backslash from a `.\script.ps1` path | Use forward slashes (`./script.ps1`), or run it from PowerShell |
| `Unrecognized argument: <arg>`, or an option that seems to do nothing | A misspelled or unsupported option; most apps ignore unknown options without a word, including a flag spelled as in the README but not in the parser | Fix the option from `--help` and the parser |
| `ERR+<n>` where a description should be | The app passed its own positive error code to the SDK's error-string function, which knows only SDK statuses | Read the app's error table in its `.cpp`; the line before usually names the file or option |
| Windows exit code `0xC0000005` (access violation) or `0xC0000409`, nothing printed | A crash: a sample defect, a missing required input, or an SDK defect | Check the inputs and required options first; with a stack trace, note the top frames and module names for the report |

## Download and install

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| `'charmap' codec can't encode character` from an `ngc` command (Windows) | The NGC CLI's progress spinner can't print when its output is captured | Add `--format_type json`; `PYTHONUTF8` doesn't help |
| An NGC authentication error from the feature install script, such as `ERROR: NGC authentication failed` | The key is unset in this shell, so the script uses the NGC CLI's saved, possibly old, key (where this platform's script reads it); `sudo` drops the variable | The user renews the key in the NGC web UI and sets it in their own shell |
| `No models found ... (this is normal for some features)` | Some features have no model files of their own; the same note appears when NGC has no models for the GPU value used | Check the compute capability the script used against `nvidia-smi`; if the feature needs models, reinstall for this GPU (ai4m-ar-sdk-setup) |
| Features installed, but CMake doesn't see them | They went into a different SDK copy from the one in `CMakeCache.txt` | Compare the SDK root in `CMakeCache.txt` with where the features went |
| An app skipped whose feature isn't in the install script's list | The NGC account isn't entitled to that feature (some need separate access), or this platform doesn't offer it | Say so; access is the user's to request on NGC |
| `Permission denied (publickey)` when cloning the samples | The clone uses SSH | Clone over HTTPS |
| `cannot be loaded because running scripts is disabled` when running the feature install script | PowerShell's execution policy blocks scripts in this window | With approval, `Set-ExecutionPolicy Bypass -Scope Process` in that window only; never machine or user scope |
| `AuthorizationManager check failed` when running the feature install script | The script carries the "downloaded from the internet" mark, and the policy wants a confirmation that a non-interactive shell can't show | With approval, the process-scoped bypass above, or unblock that one file; never change the policy for the machine |
| `ERROR: Features directory not found at: <path>` and `This does not appear to be a valid AR SDK installation` | The script was started from another folder; it finds the SDK relative to the current folder | Change into `<ARSDK_ROOT>/features` and run it there |
| `ERROR: NGC API key not found` | The key variable is unset in this shell and no NGC CLI configuration exists | The user sets the key in their own shell (Instruction 1 checks it without printing it) |
| `WARNING: Could not retrieve feature list from NGC` from the list option (exit 0), or `Could not determine latest version` for every feature | The key is wrong or expired (a personal API key isn't checked until the first query), or a proxy or firewall blocks NGC | The user checks and renews the key in their own environment and their network access to NGC; re-run the list option |
| `ERROR: Could not determine latest version for <feature>`, then `ERROR: 0 features installed`; the feature is missing from the list option's output | A misspelled feature name, or the NGC account isn't entitled to that feature (some need separate access; the NGC CLI then reports a 402 permissions or subscriptions error); an invalid personal API key prints the same text | Tell the causes apart without the key (below the table); access is the user's to request on NGC, then install the feature (ai4m-ar-sdk-setup). An install of all features can exit 0 while one failed, and its closing summary can leave the failed feature out: list the installed feature folders and their version headers instead of trusting the exit code or the summary |
| `WARNING: No models found for <feature> SM<arch>`, then the feature reports installed | No models for that compute capability; the script still marks the feature installed, so the app fails later at load | Compare the GPU value the script used with this GPU's compute capability; check the requirements page; reinstall for the right GPU (ai4m-ar-sdk-setup) |
| `ERROR: Could not auto-detect GPU architecture` | No working driver in this session, or the detection helper can't run | Check `nvidia-smi`; pass the GPU value the script's help lists (ai4m-ar-sdk-setup) |
| `ERROR: GPU compute capability <n> is not supported` | The value isn't one this platform's script accepts (its help lists them), or the GPU isn't supported | Compare `nvidia-smi`'s compute capability with the script's list and the requirements page |
| A feature version `is not compatible with` or `is incompatible with SDK version` | The feature release doesn't match the SDK Core: major and minor must match | Install a feature version that matches the SDK Core, or the matching SDK Core (ai4m-ar-sdk-setup) |
| `SKIP: <feature> is not supported on Windows on Arm` | That feature has no Windows on Arm build | Expected; say so |
| Multi-GPU machine: models load on one GPU and fail on another | The script auto-detects the first GPU and installs its models | Install for the GPU that runs the app (the script's README covers selecting it; ai4m-ar-sdk-setup) |
| `unsupported linux version` from the Linux build script | The distribution isn't in the script's list, which can differ from the docs' list | Compare `/etc/os-release` with the script and the requirements page; a supported OS is the fix |

Telling apart the causes of `Could not determine latest version for <feature>`, without touching the key:
- Name: compare it with the app's CMake pin and the script's list option, which can leave out a feature the
  account can't access.
- Key and network: if other features installed in the same run, both work.
- Access: `ngc registry model list "<org>/<team>/<feature>:*" --format_type json`, with the org and team the
  install script queries, if the NGC CLI is installed; the CLI reads its own saved key. Run it only with the
  user's explicit approval at this step; otherwise give them the command. A 402 error saying the key does not
  have correct permissions (or subscriptions) means the account has no access to that feature.
- Never rebuild the script's request yourself: it needs the key.

## Configure and build

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| Configure and build exit 0, but an app's executable is missing | A missing feature skips the app with only a warning (`Skipping`, `is not available`) | Search the configure output for those words; list the executables produced |
| `REQUIRED FEATURE: <name> VERSION: <ver> is not available.` although the feature is installed; often every app is skipped | The samples and the SDK are from different releases; the message shows the version the samples **require** | Compare the pins with the installed feature headers under the samples' version-check rule; fixes below |
| `Required feature <name> is not available.`, then `Skipping <App>.` | The feature isn't installed in the SDK that `ARSDK_ROOT` points to | Install it (ai4m-ar-sdk-setup), or point `ARSDK_ROOT` at the SDK that has it |
| A bundled video won't open, or an OpenCV DLL "is not designed to run on Windows" | Git LFS pointer files (a ZIP download, or a clone without Git LFS) | `git lfs install`, `git lfs pull`, then rebuild with `--clean-first`: the copies next to each app stay pointers until then |
| `Sample asset <path> used by <App> is still a Git LFS pointer file.` or `... was not found.` (configure stops); a linker error about an invalid or corrupt `.lib`; or a start-up exit `0xC000012F` with nothing printed | Git LFS pointer files, as above; the samples' configure step checks the bundled media, and the bundled OpenCV DLLs are Git LFS files too | With approval, `git lfs install` and `git lfs pull` in the checkout, then configure again |
| `MSB1008: Only one project can be specified` or `Switch: M:/` | Git Bash turns `/m` into a path | `cmake --build <build> --config Release --parallel`, or use PowerShell or cmd |
| `ARSDK not found` | CMake reads the `ARSDK_ROOT` cache variable, not an environment variable; or a stale cached value | Pass `-DARSDK_ROOT=<path>`; use a fresh build folder if it persists (ask before deleting the old one) |
| `Unable to deduce SDK version` before `ARSDK not found`, with an `ARSDK_ROOT:` status line that shows the samples checkout or another wrong folder | `ARSDK_ROOT` wasn't passed (the status line then shows the samples checkout), is misspelled, or points inside the SDK instead of at its root | Pass the folder that holds `arsdk_version.h` |
| After pointing `ARSDK_ROOT` at another SDK, the `ARSDK_ROOT:` status line still shows the old one, and the wrappers keep its paths | The existing build folder's cache keeps the paths found for the old SDK, and the old root is derived from them again | Re-configure with `cmake --fresh` (CMake 3.24 or later), or into a new build folder (ask before deleting the old one) |
| An app skipped although "its" feature is installed | Its `CMakeLists.txt` pins another feature too, and the check stops at the first missing one | Read that app's `CMakeLists.txt` |
| The build succeeded but the `Release` folder has no executables | The Visual Studio generator builds Debug unless `--config Release` is passed | Look in the `Debug` folder, or rebuild with `--config Release` |
| `Invalid feature. Header not matching feature name: <folder>` | A stray folder (a backup or half-extracted copy) in `<ARSDK_ROOT>/features/` | Move it out, with approval |
| A CMake deprecation warning about older CMake versions | The samples declare an old minimum | None needed; it is harmless |
| `No CMAKE_CXX_COMPILER could be found` or `Could not create named generator` | The Visual Studio C++ workload is missing, or the generator name doesn't match the installed Visual Studio | Compare with the samples README's prerequisites; installing belongs to ai4m-ar-sdk-setup or the user |
| `is not supported on Windows on Arm` warnings, then skipped apps | Those features have no Windows on Arm build | Expected on Windows on Arm; say so |
| Triton client apps never built | They build only on Linux, with the Triton option on (`apps/CMakeLists.txt`) | Expected on Windows; on Linux check the option and the client library (ai4m-ar-sdk-setup) |

Fixes for the release mismatch, in order: check out the samples release that matches the installed SDK; install the
required feature version (ai4m-ar-sdk-setup); edit the pin only if the user asks (unsupported, and it may not compile).

The version check accepts only the same major and minor release with an equal or later release number, so a newer
minor feature release fails it too.

## Start-up and model load

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| "`<name>.dll` was not found"; PowerShell or cmd print nothing (exit `0xC0000135`); Git Bash prints `error while loading shared libraries` | The executable was started directly. The samples don't copy the SDK, feature and OpenCV DLLs; the wrapper adds their folders to PATH | Run through the wrapper, or put the wrapper's PATH first for that one process |
| `WARNING: Model path not specified`, then `The file could not be found`; or `[E] loadTrtModel: model file does not exist at the path ...` | The apps set the model folder only when the option is given (otherwise the SDK tries an environment variable that a ZIP install doesn't set, or the current folder); a wrong folder fails the same way, and the log's full path shows where the SDK looked | Pass the model folder the wrapper passes, quoted |
| A wrapper that used to work now fails | The SDK or the samples moved, so the wrapper's paths are stale | Reconfigure and rebuild |
| `NVCV_ERR_LIBRARY`, `NVCV_ERR_TRT_*` or an entry-point error (Windows) | Another CUDA, TensorRT or cuDNN copy earlier on PATH loads instead of the SDK's own | Run `where <dll>` in that window; run through the wrapper |
| Model, configuration or TensorRT errors at load, with the model folder correct | Models installed for another GPU or copied from another machine, or another GPU runs the app | Check which GPU runs it; reinstall the features for this GPU (ai4m-ar-sdk-setup) |
| `NVCV_ERR_UNSUPPORTEDDRIVER`, `NVCV_ERR_UNSUPPORTEDGPU` or `NVCV_ERR_CUDA_DRIVER`, or `nvidia-smi` shows no GPU | The driver is below the release's minimum, the GPU or deployment isn't supported, or a hybrid laptop runs the app on its integrated GPU | Compare with the requirements page (`sources-of-truth.md`). The user updates the driver from NVIDIA's official downloads; an unsupported GPU has no software fix |
| `Cannot find nvCVImage DLL or its dependencies`, then the app's initialization fails | The SDK's `bin` folder isn't on PATH (OpenCV's is): the app starts, but the SDK loader compiled into it can't find the SDK libraries | Run through the wrapper, or put the wrapper's PATH first for that one process |
| `There was a problem deserializing the inference runtime engine` at load | The feature's model files are missing, truncated by an interrupted download, or installed for another GPU (another compute capability); some features report this instead of a file-not-found status | Check the model folder for this feature and this GPU; reinstall the feature for this GPU (ai4m-ar-sdk-setup) |
| `Cannot find <file>: ...` with the file-not-found description, before any frame | A data file the app expects in the model folder (shipped with the SDK) isn't in the folder passed | Pass the SDK's model folder itself, as the wrapper does |
| `Error loading the dynamic library`, or `[E] Failed to load library: <name>. ...` (the library file was not found, or has missing or corrupt dependencies) | The feature isn't installed in the SDK that runs; or a feature or SDK library, or one of its dependencies, isn't on the loader path | Check `<ARSDK_ROOT>/features/`; run through the wrapper; check `where <dll>` (Windows) or `ldd` (Linux) in that shell |
| A different SDK release loads than the one the wrapper names (Windows) | The SDK loader also searches the SDK's default installer folder under Program Files before PATH, unless the documented DLL-path variable says to use the app's search path | Check that folder for an older SDK; set the variable for the one process only (Environment Variables page) |
| Apps started without the model folder option load old or wrong models, or another SDK copy | The model-folder or DLL-path variable from the Environment Variables page is set for the user or the machine instead of one process | Check those variables (names only, no values in reports); passing the model folder explicitly avoids it |
| `There is a version mismatch between the library and the feature` | A feature from another release than the SDK Core | Install matching features (ai4m-ar-sdk-setup) |
| Linux: `error while loading shared libraries: ... cannot open shared object file` | The executable was started without the environment `setup_env.sh` sets | Run the wrapper, or source `setup_env.sh` from the app folder in that shell |
| Linux: `ERROR: Could not find <x>` from a wrapper | `setup_env.sh` can't find the CUDA, TensorRT, SDK library or model folder at the versions the samples were configured for | Compare its search paths and versions with what is installed (`sources-of-truth.md`); installing belongs to ai4m-ar-sdk-setup |
| `GLFW initialization failed` or `renderer initialization failed` | The app draws with OpenGL and needs a desktop session on the NVIDIA GPU (not a service, SSH or GPU-less remote session) | Run it from the user's desktop session |

## Arguments and inputs

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| `ERROR: ... please specify ...` or `... are required` right after start | A required option is missing; some apps name it, others print only usage | Add the option from `--help`; don't reinstall |
| `[E] Invalid ...`, or a size or ratio error | The value breaks a rule the `[E]` line names | Use a value it lists; the app README lists the supported sizes and ratios |
| A status at load such as `Some parameters are not appropriately matched` or `An invalid parameter value has been supplied`, with an `[E]` line naming a rule | An option value, or a combination of options, the feature doesn't support | Use the values and combinations the `[E]` line, `--help` and the README give |
| `Error: Could not open video`, or `ERROR: Unable to open the input video file "<file>"` then `no video source has been found` | A wrong or relative path (wrappers run in the executable's folder), a Git LFS pointer instead of the sample video (a file of about 130 bytes; the message is the same as for a missing file), an image given to an app that reads video, or a codec OpenCV can't read | Check the path from the folder the app runs in and the file size; check the README for accepted inputs; for codecs, the README's backend notes |
| The file name in the error is only the first word of the path | A path with spaces wasn't quoted, so the rest became separate arguments | Quote the whole option, for example `"--in=<path with spaces>"` |
| An audio, annotation or companion file is rejected | It breaks a rule the error line or the app README states (format, sample rate, one file per input, matching frame count) | Convert or fix it as the README describes |

## Output

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| `ERROR: Unable to open the output video file "<file>"` | The output folder doesn't exist or isn't writable, the chosen codec isn't available, the input isn't a video (the writer gets no frame size or rate), or the output is too wide for the encoder (a side-by-side view of a wide input; the eye-contact README limits it to below 4K width) | Create the folder (in the user's workspace), keep the default codec, check the input, or turn off the side-by-side view or use a smaller input |
| An empty output after a later failure | The app opens the output before the effect loads | Delete empty outputs this session made, then retry |
| `Could not open codec 'libopenh264'` or `OpenCV: FFMPEG: tag ... is not supported` | Informational, from OpenCV's FFmpeg backend (Linux, or Windows with the optional backend file); OpenCV falls back to another codec | None needed; if the run fails, the next `ERROR` line is the real failure |
| Output without audio, or a packaging or metadata step fails (`'ffmpeg.exe' is not recognized`) | `ffmpeg` and `ffprobe` aren't on PATH; the README requires them for scripts that extract or mux audio | Tell the user; installing them goes to ai4m-ar-sdk-setup or the user; then re-run the same step |
| A codec still can't be read after installing `ffmpeg.exe` | OpenCV needs its own FFmpeg backend file | Follow the app README |
| The codec option changes nothing, or some codecs fail with `Unable to open the output video file` (Windows) | Without OpenCV's FFmpeg backend, the system encoder writes the video and ignores most codec choices | Keep the default codec, or add the backend file as the app README describes |
| The run never ends, waiting for a key | A webcam or preview wrapper | Don't run it unattended; use file input and an output file |

## Sample-app defects

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| Exit code 0 or a completion message, but no usable output | A status not stored before a bail-out, or a mode that writes only some of its outputs | Validate the output; exit code 0 alone proves nothing |
| An option does nothing | The variable it sets never reaches the SDK (follow it in the parser) | Use another option or app, and tell the user |
| A debug or diagnostic option makes the app crash | The option writes to a file the app never opens in that mode (follow it in the source) | Run without it, and tell the user it is a samples defect |
| The output file named on the command line doesn't exist, or one of several outputs is empty | Some apps treat the output name as a prefix and add suffixes; some modes write only one of their outputs | Look for files that start with the name (README and parser); check the mode before calling a run failed |
| README, `--help` and the parser disagree | A samples defect | The parser decides; tell the user about the mismatch |

## Performance

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| Low FPS with low GPU utilization | The samples decode and encode video on the CPU with OpenCV; a preview window and pageable memory add to it | Measure first; then the pinned-memory option (`--help`), no preview, a Release build, one change at a time |
| Out of GPU memory (`NVCV_ERR_CUDA_MEMORY`) | Other GPU programs, resolution, quality mode or batch size | Close other GPU programs, or lower the settings |
| Slow first load on Windows on Arm, or every load slow | Models are optimized and cached on first load; slow every time means the cache isn't writable or is off | Point the cache options (`--help`) at a writable folder |
| Slow only at start | Model load and engine set-up; some features document a start-up delay | Time the first frames separately from steady state |
| A run seems to hang, or is killed after a few minutes | Some features take seconds per frame on long, high-resolution or crowded inputs; an agent's command time limit ends the run | Try a short clip first; run long inputs in the background or the user's terminal |
| A laptop runs much slower than expected | The app runs on the integrated GPU, or the system is on battery or a power-saving mode | Check which GPU runs it (`nvidia-smi` while it runs) and the power mode |

## Triton

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| `Error connecting to the server at <address>.` or `Error connecting to the Triton server at <address>.` | The server isn't running, or the address, port or container port mapping is wrong | Check the process or container, the port, readiness and the address; starting the server belongs to ai4m-ar-sdk-setup or the user |
| `Error creating the <Effect> feature on the server at <address>.` | The model isn't `READY` (the server's start-up log says why), a wrong effect name, or a release mismatch | Read the start-up log; take the effect name from `--help`; use the same release for client and server |
| Failures with the default transport and a remote server | CUDA shared memory works only on the same machine and GPU | Use the network option |

## Containers

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| `could not select device driver "" with capabilities: [[gpu]]` | Docker has no NVIDIA runtime: the NVIDIA Container Toolkit isn't installed or not configured for Docker | The user installs and configures it from its install guide (`sources-of-truth.md`); it changes the Docker daemon, so never do it yourself |
| No GPU or CUDA errors inside the container, while the host's `nvidia-smi` works | The container was started without GPU access, or the host driver is below the release's minimum | Start it as the samples' run script does (`--gpus`), with approval; compare the driver with the requirements page |
| `Unable to find image` | The image wasn't built, or its name or tag differs from `docker/docker_config.sh` | Use the exact name and tag from that file; building the image belongs to ai4m-ar-sdk-setup |
| `permission denied while trying to connect to the Docker daemon socket` | The user isn't allowed to use Docker without `sudo`; the samples' scripts use `sudo` | Ask before any `sudo`; group changes are the user's decision |
| `No features in features directory` when building the image | No models are installed in the SDK the image copies | Install the features first (ai4m-ar-sdk-setup) |
| A webcam wrapper or a Triton client fails inside the container | The container supports offline mode only, and the Triton server runs in its own container | Use the offline wrapper; run Triton clients on the host |
