# Choosing an app and its option values

Use this while finding, choosing and configuring an app (SKILL.md, Plan steps 3 to 5). Each app's README and
`--help` (and its argument parser when they disagree) say what it does, which options it takes, its
defaults and its limits; read them there. This file only adds judgment.
The SDK uses 'feature' and 'effect' interchangeably.

## Finding the app

- Translate the user's words into the effect names the READMEs use (the table below is a starting point, not
  a limit), then search every app README, not just the app names: one effect can be a mode of an app named
  for something else.
- The samples README can call an app by a name that differs from its folder; trust the executables you find.
- If no built app does it, say so. Do not substitute an effect that only looks similar.
- Do not present a general-purpose tool (an image library's face detector, another pose library) as the
  SDK's result; at most offer it as a clearly labelled alternative.
- If the app is in the checkout but not built, hand off to ai4m-ar-sdk-setup.
- That includes an app whose feature could not be installed because the account lacks access to it (some
  features need separate access on NGC); do not look for a workaround. If the README, the samples README or
  the CMake files say the app is not built on this platform, report it as unsupported instead; such apps
  can be skipped without any configure message.

| The user says | Effect to search for | Usually found in |
|---|---|---|
| where are the faces, face box, detect or follow a face | face detection, face tracking | `FaceTrackApp` |
| face points, facial landmarks, face keypoints | landmark detection | `FaceTrackApp` |
| expressions, blendshapes, animate an avatar, head pose | face expressions | `ExpressionApp` |
| eye contact, look at the camera, fix my gaze, where am I looking | eye contact, gaze redirection, gaze estimation | `GazeRedirectionApp` |
| lip sync, dub, make the mouth match this audio | lip sync | `LipSyncApp` |
| who is speaking, speaker boxes, active speaker | active speaker detection | `ActiveSpeakerDetectionApp` |
| body pose, skeleton, joints, motion capture, 3D body | body pose estimation, body detection | `BodyPose3DApp`, and the legacy `BodyTrackApp` (`legacy/`) |
| on our server, offload to a server, Triton | Triton client | The `*TritonClientApp` apps (`triton-clients.md`) |

## Inputs and outputs decide more than the name

- **Inputs.** Read the README's input section and usage: video only; video plus audio (one recording to
  follow, one track per speaker, or one mixed track plus a file that says who speaks when); or a side file
  such as tracking boxes or another app's data output. Ask for any input the user did not give. The README
  also states formats, sample rates, size, frame-rate, head-angle and lighting limits; check them before the
  run (`output-validation.md`). The apps read video files or a camera, not still images.
- **Outputs.** Find out what the app writes when it reads a file: an overlay video (boxes, points or labels
  drawn on the frames), a processed video (the effect applied), a data file, or several of these. Some apps
  write a data file only when an option is given; some write data only in an interactive camera mode driven
  by key presses, which cannot run unattended. If the user wants data and no built app writes it from a
  file, say so and let the user choose: the overlay video for review, a supervised camera session, or a
  small program that writes the data (ai4m-ar-sdk-dev). Never derive data from an overlay video, or parse it
  from console output the README does not document.
- An overlay or preview video is for review, not a substitute for the data; offer both when an app writes
  both.

## When more than one app fits

- If the choice changes what the user gets (quality, speed, the look, the kind of footage an app is tuned
  for), let the user choose: one line per option with its trade-off, taken from the READMEs, plus your
  recommendation. Skip the question when the user already stated a priority or asked you to pick, and name
  the alternative in the plan.
- Between a current sample and a legacy one, or a local app and a server-based client, the outputs each one
  writes from a file often decide it; say so in the trade-off.
- Technical choices (which app can read the input, an option an app ignores) are yours; state them in the
  plan.
- If only one suitable app is built, use it and say so.

## Turning the request into option values

- Pass every value that matters explicitly, read from `--help` (or the parser when needed), and report it.
  Do not rely on defaults.
- Always pass the options that select file input, keep on-screen display off and name every output.
  Defaults can be a camera, a window, a name derived from an input path (written next to the user's file),
  or a fixed name in the current folder.
- Derive numbers from the probed input. Never silently change the aspect ratio or the frame rate, or cut one
  input to match another's duration; ask instead.
- Some options change the output's geometry or content (side-by-side views, composite panels, overlays on or
  off, 2D or 3D results, the number of points): choose what the user asked for and state the expected output
  size and fields in the plan.
- Where an app needs an extra asset (a face model for rendering, a file of tracking boxes) or a property of
  the source (such as the spoken language or how fast the head moves), use what the user gave or what ships
  with the samples or the SDK, and ask if neither fits.
- Never pass options that loop or repeat the input: the run would not end.
- If the request needs more than one effect, plan and order the stages as in `chaining.md`.
- Pass on a README's caveats (frontal faces, clean speech, lighting) when they apply.
- Server-based processing only when the user asks for it (`triton-clients.md`).
