# Choosing an app and its option values

Use this while finding, choosing and configuring an app (SKILL.md, Plan steps 3 to 5). Each app's README and
`--help` (and its argument parser when they disagree) say what it does, which options it takes, its
defaults and its limits; read them there. This file only adds judgment.
The SDK uses 'feature' and 'effect' interchangeably.

## Finding the app

- Translate the user's words into the effect names the READMEs use (the table below is a starting point, not
  a limit), then search every app README, not just the app names: one effect can be a mode of an app named
  for something else.
- If no built app does it, say so. Do not substitute an effect that only looks similar.
- If the app is in the checkout but not built, hand off to ai4m-vfx-sdk-setup.

| The user says | Effect to search for | Usually found in |
|---|---|---|
| bigger, higher resolution, 4K, 1080p, sharper, enhance | video super resolution, upscale | `VideoSuperResEffectApp`, `UpscalePipelineApp` |
| smaller, lower resolution, shrink, several sizes for streaming | downscale | `DownscaleEffectApp` |
| grainy, noisy, low light, blurry, soft, out of focus | denoise, deblur | `DenoiseEffectApp`, and the clean-up modes of `VideoSuperResEffectApp` |
| blur, remove or replace the background, green screen, cut me out, matte | green screen, background blur | `AigsEffectApp` |
| relight, warm, cool or studio lighting | relighting | `RelightingEffectApp` |
| smoother, higher frame rate, slow motion | video frame generation | `VideoFrameGenerationEffectApp` |
| interlaced, combing, old TV or tape footage | deinterlacing | `DeinterlacingEffectApp` |
| HDR, HDR10, for my HDR TV | SDR to HDR | `TrueHDREffectApp` |
| many images or clips at once | batch | `BatchEffectApp` (it also builds `BatchDenoiseEffectApp` and `BatchAigsEffectApp`) |

## When more than one app fits

- If the choice changes what the user gets (quality, speed, the look, the kind of footage an app is tuned
  for), let the user choose: one line per option with its trade-off, taken from the READMEs, plus your
  recommendation. Skip the question when the user already stated a priority or asked you to pick, and name
  the alternative in the plan.
- Technical choices (which app can read the input, an option an app ignores) are yours; state them in the
  plan.
- If only one suitable app is built, use it and say so.

## Turning the request into option values

- Pass every value that matters explicitly, read from `--help` (or the parser when needed), and report it.
  Do not rely on defaults.
- Derive numbers from the probed input. Never silently change the aspect ratio, approximate a frame-rate
  factor, or ask an app to shrink what it can only enlarge; ask instead.
- Where an app needs an extra asset (a lighting map, a background image) or a property of the source (such
  as field order), use what the user gave or what ships next to the executable, and ask if neither fits.
- If the request needs more than one effect, plan and order the stages as in `chaining.md`.
- Pass on a README's "not recommended for" caveats when they apply.
- Server-based processing only when the user asks for it (`triton-clients.md`).
