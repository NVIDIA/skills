# Probing inputs and validating outputs

How to measure media and what counts as a pass.

## Choosing a probe (say which one was used)

1. **`ffprobe`/`ffmpeg`.** Most complete: codec, pixel format, HDR tags, audio, and a full decode check.
2. **Another tool already on the machine that can decode the file**, for example OpenCV through a scripting
   language such as Python. Measure what it can (size, frame rate, decoded frame count, codec), decode every
   frame as the decode check, and say what it cannot report (often HDR tags and audio). If you use Python,
   try every interpreter on `PATH` (and any launcher's versions) before deciding a library is missing; an
   isolated interpreter may not see user-installed packages.
3. **Size and duration only** (for example the OS file properties): proves almost nothing. Report the
   output as "not fully validated".

For uncompressed WAV audio, a WAV reader such as Python's standard `wave` module reports sample rate,
channels, sample width and frame count. For data files, use a JSON parser already present (a scripting
language's standard JSON support, `jq`, or PowerShell's `ConvertFrom-Json` on Windows); plain-text tables
can be read line by line. If nothing can parse the file, report it as not fully validated.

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
- **Is each input the kind the app opens?** A still image may not open as a video input, and a file of the
  wrong kind (an audio file given as the video) can open with no frames and then fail with a misleading
  error that names the output. If the user has a still image and the app reads only video, say so;
  converting it to a short clip is a workaround to offer, clearly labelled, never to apply silently.
- **Bit depth:** check the README for the bit depth the app reads and writes (often 8 bits per channel).
- **Size limits and input types** stated in the README.
- **Audio inputs:** the README states what the app accepts (container, sample rate, channels, sample
  format; some WAV variants are rejected); multi-channel files may be refused, and all tracks for one video
  may need the same sample rate. Measure every track. If one does not match, plan an `ffmpeg` conversion
  into the run folder, keep the original untouched, and tell the user it resamples or mixes down.
- **Inputs that must line up:** compare the duration of the video with its audio tracks, and of the tracks
  with each other. The README says what the app does when they differ (for example stop at the shorter one,
  or extend one); state the expected output duration in the plan, and ask when the difference is large.
- **Side files** (tracking boxes, another app's data): check the documented format before the run, such as
  the header line, the columns, and frame indices that cover the video's frames.
- **Is the input real media?** A tiny file in a samples checkout may be an un-pulled Git LFS pointer; that
  is a setup problem (ai4m-ar-sdk-setup).
- **Disk space** for the expected output (see below).

## What counts as a pass

- The file exists, is nonempty, and is newer than the run's start time.
- Apps can create their output files before they fail, and some create an empty companion file for an output
  the selected mode does not produce. An empty file is a failure unless the README or parser shows that the
  mode does not produce that output; then report it as expected and leave it out of the delivered outputs.
- It **decodes from start to end**. A failed or interrupted run can leave a zero-byte or unfinished video
  that exists but cannot be read; "moov atom not found" or a failure to open means the output is invalid.
- Every planned property matches (counts exactly, rates and durations within rounding). A mismatch is a failed
  check with the measured and expected values; the request is not complete unless the user accepts it.
- Expected size is the input's unless the app writes side-by-side, composite or panel frames, whose size you
  derive from the README or the parser before the run. Expected frame count is the input's unless the README
  documents trimming (for example to the shorter of video and audio) or extension. The codec is the one
  actually written, which can differ from the codec option passed.
- **The effect actually happened.** An output identical to the input, or to a run without an image-changing
  option, means the app may have ignored it: report it as not confirmed, not as success.
- On an overlay video, the overlay appears on frames where the subject is visible.
- Companion files (masks, side outputs) are found by listing the files the run created, then checked against
  the README.

## What counts as a pass: data files

- The file exists, is nonempty and is newer than the start time. A file that ends mid-record, or a JSON
  document without its closing brackets, means the app stopped early.
- **It parses:** for JSON Lines, every nonempty line is one JSON object; for JSON, the whole document; for a
  text table, the documented columns on every line.
- **Record count and indices:** one record per input frame unless the README says otherwise (an app that
  delays results internally still emits one per frame once it flushes at the end of the input). Frame
  indices start where the README says and increase by one, with no gaps or duplicates. Compare with the
  decoded input frame count and with the count the app prints, if it prints one.
- **Fields:** the names and array lengths the README documents; when the README and the writer in the app's
  source disagree, the source decides. Field names differ between apps; never assume one app's schema for
  another.
- **Plausible values:** every number finite; boxes and 2D points mostly inside the frame (points of a body
  part out of view can fall outside it); confidences and scores within their documented range; IDs stable
  across frames for a subject who stays in view; rotations given as quaternions of unit length. Units and
  axes of 3D results are in the AR SDK documentation's appendices.
- **The effect actually happened:** some records have detections when the footage shows the subject. Empty
  records throughout such footage are a failure; if the subject may simply not be detectable (too small,
  turned away), say so and let the user decide.

## What these checks cannot show

Whether points sit on the right features, whether the right person is marked as speaking, whether lips
match the speech, or whether redirected eyes look natural. Report these as not validated, and offer the
overlay video, or a few frames extracted into the run folder, for the user to review.

## Expected values

Derive each expected value from the probed input, the plan and the app's README: size, frame count, frame rate
and duration after the effect, and the format, record count and fields of each data file. Do this before
running, so each check compares against a value fixed in advance. A requested codec does not fix what the
writer stores or which container can hold it: promise lossless output or a pixel format only after probing a
short test output.

## Audio, metadata and size

Check whether the output keeps what the user needs; the sample apps are demos, not transcoders.

- **Audio:** if the user needs the original audio and the duration is unchanged, add a stage that copies the
  original audio into the processed video, then re-validate it. Compare each stream's start time (`ffprobe`
  `start_time`) with the source: the audio-to-video offset must not change. If the duration changed, say the
  audio cannot stay in sync without retiming, and ask.
- Many apps write video without sound, including when the video was driven by a recording; re-attaching
  that recording is the same kind of stage. If the output was cut to the shorter input, the audio must be
  cut the same way; say so before running.
- **Wrapper finishing steps:** if a wrapper runs steps after the app (re-attaching audio, copying color tags
  from the input, re-encoding), plan the same steps as stages or tell the user what the bare app output
  lacks.
- **File size:** if the output is much larger than the input and size matters, offer a re-encode stage with
  `ffmpeg` and say it is lossy.
- **Codec:** the video writer a build uses can override the codec option, so a lossless option described in
  the samples README may not take effect, and some codecs fail to open. Report the codec actually written.
- **Encoder limits:** if the output writer fails for a requested size or frame rate, plan within the limit
  or use the lossless codec option the samples README describes, if this platform's writer honours it.
