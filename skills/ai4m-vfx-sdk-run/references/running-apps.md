# Running a built sample app on the user's files

How to find a built app, run it with the user's arguments in the environment its wrapper sets up, and decide
what to do with the result.

## Finding the built apps

- Search for executables, not app folders: under the build folder (the one whose `CMakeCache.txt` points at
  the samples checkout) or, on Linux, the install folder that `build_samples.sh` uses (read the script for
  its option and default). CMake creates a folder even for a skipped app, and one folder can hold several
  executables.
- If the build folder cannot be found, ask the user where they built.
- No executable for the app means it was skipped or is not built on this platform: hand off to
  ai4m-vfx-sdk-setup.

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
- never passes camera or on-screen display options in an unattended run.

On Windows, write the stage script in PowerShell (`.ps1`): set `$env:PATH` inside it, call the executable
with `&` and end with `exit $LASTEXITCODE`, and run it with `powershell -NoProfile -File <script>`. If the
execution policy blocks the script, tell the user and ask before adding `-ExecutionPolicy Bypass`, which
applies only to that one PowerShell process. Do not generate `.bat` files: line endings, `%` escaping and
quoting break them easily. On Linux, use a POSIX shell script.

Run `--help` through the same environment; without it the executable may not start. If the wrapper's setup
reports a missing component, stop and hand off to ai4m-vfx-sdk-setup. Ask before using elevated privileges.

## Running in a container

If the samples were built into a container image, the apps exist only inside it. Read the samples' Docker
README, run script and Dockerfile as text for the image, the install folder, how a host folder is shared,
and what does not run inside the container. Then:

- check Docker with `docker info`, not by probing its socket or searching the disk: if the `docker` command
  is missing or cannot reach its daemon, stop and hand off to ai4m-vfx-sdk-setup; never install or start Docker,
  and never fall back to a host run;
- run each stage non-interactively, executing the app directly in a fresh container that is removed
  afterwards, with the same GPU access and mounts the run script uses; its interactive shell cannot be
  driven by an agent;
- name the image exactly as the samples' Docker configuration does, including its tag, confirm that image
  exists locally, and pass `--pull=never` so Docker cannot download it; never rely on an implicit `latest`
  tag;
- mount the folder that holds the inputs read-only, map the run folder for the outputs the way the run
  script maps its shared folder, and use container paths in the app's options;
- ask before any use of `sudo`, including on output files, which the container may write as root; building
  or changing images belongs to ai4m-vfx-sdk-setup.

Use the container only on a host the samples' Docker README supports; otherwise run a host build.

## Building the command

- Take option names, value syntax and defaults from `--help`; check the parser when `--help` and the README
  disagree or a value is unclear. An unsupported option may be ignored with only a printed message, or
  silently.
- Check how the app tells images from video, and whether it takes inputs as options or as positional
  arguments.
- Long runs can take minutes: use a generous timeout or run in the background, and do not stop a run that is
  still making progress (a stopped run leaves an unfinished output file).

## After the run: what to do next

Decide from the printed output, not from the exit code's number; what an error means belongs to
ai4m-vfx-sdk-troubleshoot.

| What happened | Next step |
|---|---|
| Exit code zero | Validate the outputs (`output-validation.md`); zero alone is not success |
| Usage text, an ignored-option message, or a bad path or format | Fix the command from `--help` and the parser, tell the user what changed, retry once, then hand off to ai4m-vfx-sdk-troubleshoot |
| Any other error, a crash, or no output at all | Check that the environment matches the wrapper's, then hand off to ai4m-vfx-sdk-troubleshoot with the command, the exit code and the printed error |

Record the exit code from a shell that reports it faithfully (on Windows, PowerShell or `cmd`; POSIX-style
shells such as Git Bash can misreport it), and always keep the printed error line.
