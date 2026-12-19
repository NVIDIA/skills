# Probing inputs and validating outputs

How to measure media and what counts as a pass.

## Choosing a probe (say which one was used)

1. **`ffprobe`/`ffmpeg`.** Most complete: codec, pixel format, HDR tags, audio, and a full decode check.
2. **Another tool already on the machine that can decode the file**, for example OpenCV through a scripting
   language such as Python. Measure what it can (size, frame rate, decoded frame count, codec), decode every
   frame as the decode check, and say what it cannot report (often HDR tags and audio). If you use Python,
   try each interpreter on `PATH`; an isolated interpreter may not see user-installed packages.
3. **Size and duration only** (for example the OS file properties): proves almost nothing. Report the
   output as "not fully validated".

Do not install a tool; use what is present. Report which checks were skipped and why.

Rules:

- Measure the input and the output with the same probe and the same method (decoded frame counts, not
  container estimates).
- Frame rates may be fractions such as `30000/1001`; compare numerically with a small tolerance.
- Record measured values, so they can be shown against the expected ones if the user asks.

## Checks before a run

- **Can the app decode the input?** Probe it with the same library family the apps use where possible, or
  plan a short trial stage. If the app cannot read it, plan an `ffmpeg` transcode to a widely supported
  codec as stage 0 and tell the user it re-encodes. Read the app README's dependencies section for decoder
  back-ends it needs on each platform.
- **Bit depth:** check the README for whether video keeps more than 8 bits; still-image paths may differ.
- **Size limits and input types** stated in the README.
- **Is the input real media?** A tiny file in a samples checkout may be an un-pulled Git LFS pointer; that
  is a setup problem (ai4m-vfx-sdk-setup).
- **Disk space** for the expected output (see below).

## What counts as a pass

- The file exists, is nonempty, and is newer than the run's start time.
- It **decodes from start to end**. A failed or interrupted run can leave a zero-byte or unfinished video
  that exists but cannot be read; "moov atom not found" or a failure to open means the output is invalid.
- Every planned property matches. A mismatch, even by one frame, is reported as a mismatch with the measured
  value; the user decides whether it matters.
- **The effect actually happened.** An output identical to the input, or to a run without an image-changing
  option, means the app may have ignored it: report it as not confirmed, not as success.
- Companion files (masks, side outputs) are found by listing the files the run created, then checked against
  the README.

## Expected values

Derive each expected value from the probed input, the plan and the app's README: size, frame count, frame rate
and duration after the effect, the byte size of raw output, and HDR tags for HDR output. Do this before
running, so each check compares against a value fixed in advance. A requested codec does not fix what the
writer stores or which container can hold it: promise lossless output or a pixel format only after probing a
short test output.

## Audio, metadata and size

Check whether the output keeps what the user needs; the sample apps are demos, not transcoders.

- **Audio:** if the user needs the original audio and the duration is unchanged, add a stage that copies the
  original audio into the processed video, then re-validate it. Compare each stream's start time (`ffprobe`
  `start_time`) with the source: the audio-to-video offset must not change. If the duration changed, say the
  audio cannot stay in sync without retiming, and ask.
- **File size:** if the output is much larger than the input and size matters, offer a re-encode stage with
  `ffmpeg` and say it is lossy.
- **Encoder limits:** if the output writer fails for a requested size or frame rate, plan within the limit
  or use the README's alternative high-quality path (a lossless intermediate encoded with `ffmpeg`).
