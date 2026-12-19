# Running a built sample app on the user's files

How to find a built app, run it with the user's arguments in the environment its wrapper sets up, and decide
what to do with the result.

## Finding the built apps

- Search for executables, not app folders: under the build folder (the one whose `CMakeCache.txt` points at
  the samples checkout) or, on Linux, the install folder that `build_samples.sh` uses (read the script for
  its option and default). CMake creates a folder even for a skipped app, and one folder can hold several
  executables.
- Search the whole tree: apps can sit in nested folders (such as a legacy subfolder) and, on Windows, in a
  per-configuration subfolder; on Linux, `build_samples.sh` builds from its own copy of the sources in the
  install folder. If more than one configuration was built (each with its own wrappers), use the release
  build and say so.
- If the build folder cannot be found, ask the user where they built.
- No executable for the app means it was skipped or is not built on this platform: hand off to
  ai4m-ar-sdk-setup.
- Apps a platform does not build can be skipped without any configure message; when the README or the
  CMake files say so, report the app as unsupported here instead.
- The wrappers hold absolute paths fixed when the build was configured. If a folder they name no longer
  exists (the SDK or the checkout was moved), the build is stale: hand off to ai4m-ar-sdk-setup.

## Running with the wrapper's environment

The wrapper scripts generated next to each executable set up what the app needs at run time (library paths,
the model folder), but they are demos: they hard-code sample inputs and may delete outputs or open a window
or a camera. Read the chosen app's wrapper as text (never run it, not even to see what it does), then write
a stage script in the run folder that:

- sets the same environment and runs from the same folder as the wrapper, keeping the changes local to the
  script (never edit the user's persistent environment);
- passes every setup option the wrapper passes (such as the model folder), even if the app seems to run
  without it;
- calls the executable with the user's absolute, quoted paths and options taken from `--help` and the
  parser;
- runs as separate, planned stages only those wrapper steps the plan includes (such as an audio
  conversion), writing to the run folder;
- never passes camera or on-screen display options in an unattended run.

Several wrappers also ignore any arguments you add, name their sample inputs relative to their own folder,
and run `ffmpeg` steps before and after the app with fixed temporary names in the current folder, which
they delete afterwards. Without every library folder the wrapper adds, an app can fail to load and exit at
once with no output at all (on Windows a DLL-not-found status); with only some of them it can start, fail,
and leave empty output files behind.

On Windows, write the stage script in PowerShell (`.ps1`): set `$env:PATH` inside it, call the executable
with `&` and end with `exit $LASTEXITCODE`, and run it with `powershell -NoProfile -File <script>`. If
the execution policy blocks the script, tell the user and ask before adding `-ExecutionPolicy Bypass`,
which applies only to that one PowerShell process. Do not generate `.bat` files: line endings, `%`
escaping and quoting break them easily. On Linux, use a POSIX shell script.

On Linux, the wrappers source an environment helper generated next to the executable; it only locates the
SDK's libraries and models, sets the library search path and `PATH`, and reads no media. After reading it,
the stage script may source that helper from the app's folder, as the wrapper does, and pass the model
folder it finds; or it sets the same variables itself.

Run `--help` through the same environment; without it the executable may not start. Empty `--help` output
usually means the environment is missing, not that the app has no options. If the wrapper's setup
reports a missing component, stop and hand off to ai4m-ar-sdk-setup. Ask before using elevated privileges.

Some apps print an error after the usage and exit nonzero even for `--help`: read the text anyway, and let
the parser settle what it leaves unclear.

An app that renders a 3D view (for example an animated face model) opens a hidden window even in file mode,
so it may need a signed-in desktop session: from a service or a remote shell it may not start.

## Running in a container

If the samples were built into a container image, the apps exist only inside it. Read the samples' Docker
README, run script and Dockerfile as text for the image, the install folder, how a host folder is shared,
and what does not run inside the container. Then:

- check Docker with `docker info`, not by probing its socket or searching the disk: if the `docker` command
  is missing, stop and hand off to ai4m-ar-sdk-setup; if it cannot reach its daemon, stop and hand off to
  ai4m-ar-sdk-troubleshoot; never install or start Docker, and never fall back to a host run;
- run each stage non-interactively, executing the app directly in a fresh container that is removed
  afterwards, with the same GPU access and mounts the run script uses; its interactive shell cannot be
  driven by an agent;
- name the image exactly as the samples' Docker configuration does, including its tag, confirm that image
  exists locally, and pass `--pull=never` so Docker cannot download it; never rely on an implicit `latest`
  tag;
- mount the folder that holds the inputs read-only, map the run folder for the outputs the way the run
  script maps its shared folder, and use container paths in the app's options;
- ask before any use of `sudo`, including on output files, which the container may write as root; building
  or changing images belongs to ai4m-ar-sdk-setup.

The samples' Docker README says camera modes and server-based clients do not run inside the container. Where
it and the public documentation disagree about where the samples are installed, check inside the image
rather than choosing one.

Use the container only on a host the samples' Docker README supports; otherwise run a host build.

## Building the command

- Take option names, value syntax and defaults from `--help`; check the parser when `--help` and the README
  disagree or a value is unclear. An unsupported option may be ignored with only a printed message, or
  silently.
- Most apps ignore an option they do not know without a word, including one spelled the way a README spells
  it when the parser expects another spelling; the run then succeeds without the requested change, which
  only the effect check catches. A misspelled input option can surface as a misleading "missing input"
  error. Check every option you pass against the parser.
- Check which kinds of file the app opens, and whether it takes inputs as options, as positional arguments
  or as comma-separated lists (with a second separator for several audio tracks of one video).
- Check how it names outputs: a full file name, a prefix to which it appends suffixes (so a name ending in
  `.mp4` gains a second extension, and several files appear), or a name derived from an input path or a tag
  and written next to that input. Point every output into the run folder, which must exist before the run
  (apps do not create folders). If an app can only write next to its inputs, give it a copy of each input in
  the run folder (say so in the plan), so nothing is written beside the user's files.
- Defaults to watch: camera input when no input file or file mode is selected, a window when no output file
  is given, and outputs in the current folder or next to the input.
- A codec option can be overridden by the video writer the build uses: plan for the codec the build
  actually writes (check it on the output), expect outputs much larger than the inputs, and do not promise
  a lossless file unless one has been confirmed on this platform.
- Long runs can take minutes: use a generous timeout or run in the background, and do not stop a run that is
  still making progress (a stopped run leaves an unfinished output file).
- A heavy effect on a long or crowded clip can take many minutes and several gigabytes of GPU memory. Check
  free GPU memory (for example with `nvidia-smi`) first, say so in the plan, and do not rely on a short
  default command timeout.

## After the run: what to do next

Decide from the printed output, not from the exit code's number; what an error means belongs to
ai4m-ar-sdk-troubleshoot.

Apps return their own positive codes or negative SDK status values; read the printed error line instead.

| What happened | Next step |
|---|---|
| Exit code zero | Validate the outputs (`output-validation.md`); zero alone is not success |
| Usage text, an ignored-option message, or a bad path or format | Fix the command from `--help` and the parser, tell the user what changed, retry once, then hand off to ai4m-ar-sdk-troubleshoot |
| A camera or window opened, or the app waits for a key | Stop the process, add the file-input and display options, tell the user what changed, retry once |
| Exits at once with no output, or reports a library it cannot find | Compare the stage script's environment with the wrapper's (every folder it adds), fix it, tell the user, retry once, then hand off to ai4m-ar-sdk-troubleshoot |
| Any other error, a crash, or no output at all | Check that the environment matches the wrapper's, then hand off to ai4m-ar-sdk-troubleshoot with the command, the exit code and the printed error |

Record the exit code from a shell that reports it faithfully (on Windows, PowerShell or `cmd`; POSIX-style
shells such as Git Bash can misreport it), and always keep the printed error line. Windows PowerShell 5.1
writes redirected output as UTF-16: read the log with that encoding, and never append output in another
encoding to the same log.
