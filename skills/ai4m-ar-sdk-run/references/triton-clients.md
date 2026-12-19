# Server-based (Triton) clients: readiness check before running

Use this only when the user wants inference on a Triton server instead of on the local GPU. Everything here
comes from public documentation (the samples README, the client apps' READMEs, and the Triton-enabled SDK
documentation at `https://docs.nvidia.com/maxine/triton/index.html`).

## When these clients apply

- The samples README says which platforms build the Triton clients and how they are enabled; find them as
  executables whose app folder name mentions Triton. If none is built, hand off to ai4m-ar-sdk-setup.
- The AR samples build them on Linux only. On other platforms they are skipped without any configure
  message, so their absence there is not a build error: say the platform does not support them and offer
  the local app. README text may call a client by another name than its folder; trust the folders.
- They do not run inside the samples' container. If discovery found only a container build, stop: say that
  a host-built client is needed (ai4m-ar-sdk-setup), or offer the ordinary local app if it can satisfy the
  request.
- The server is a separate process from the server package. This skill never starts, stops or reconfigures
  it. No server or required model installed: ai4m-ar-sdk-setup. Server running but failing: ai4m-ar-sdk-troubleshoot.
- The samples' Docker README says these clients do not run inside the samples' container; use a host build.

## What to read from the client

From `--help` (and the parser if anything is unclear): the server-address option and its default, the
transport option (shared GPU memory works only when client and server are on the same machine; use the
network option for a remote server), the effect-name option and its accepted values, and how inputs and
outputs are passed (named options or positional arguments, output name patterns). Build the command from
these, not from memory.

Also read, from `--help` and the client's README, the rules across inputs (a list of videos paired with a
list of audio files, a second separator for several tracks of one video, side files per video, the same
size and frame rate for every video) and where the outputs land. If they land next to the inputs, place
copies of the inputs in the run folder (`running-apps.md`). Some client wrappers run the client several
times or add finishing steps such as re-attaching audio; plan those as stages instead of running the
wrapper.

## Readiness check (all three must pass before a client run)

1. **Endpoint reachable:** the host and port of the planned server address (or the client's default) accept
   a connection. If not, the server is not running or not reachable; stop and report.
2. **Server ready:** Triton's standard health endpoint reports ready. If the server exposes no HTTP endpoint,
   ask the user for its startup log, or use a gRPC health client if one is installed. Never assume "ready".
3. **Required models loaded:** the server's model repository index (or its startup log) lists the models for
   the effect and mode the user wants as ready. Model names belong to the server package; read them from the
   server.

Run them in order and stop at the first that fails; report what was checked, the command and the result,
and offer two paths: the user fixes the server (see the hand-offs above), or the request runs locally with
the ordinary app.

## After the run

Validate outputs exactly as for local runs (`output-validation.md`). Report the server address and the
transport used.
