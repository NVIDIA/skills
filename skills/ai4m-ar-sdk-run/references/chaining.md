# Multi-step requests (chains)

Use this when a request needs more than one app, or an app plus a conversion ("find who is speaking, then lip
sync that person", "lip sync this clip to my recording and keep the sound").

## Ordering

Classify every stage by what it does to the frames, using the app's README, and run the kinds in this order.
State each stage's kind and the reason for the order in the plan.

1. **Make it readable:** convert an input an app cannot decode.
2. **Normalize:** anything that makes frames look like ordinary camera footage (progressive, upright,
   clean). Later stages assume normal frames and amplify defects.
3. **Understand or edit content:** anything that finds or changes parts of the picture. It works best, and
   costs least, on real frames at their native size.
4. **Synthesize:** anything that invents pixels or frames. Late, so it builds on final-looking content.
5. **Change format, then finish:** output the other apps cannot read, then audio, resampling, re-encoding
   or container changes.

Rules that can change this order:

- The next stage's README wins: its input limits (size, frame rate, format) and the input conditions it
  asks for (for example frontal faces). If they force a different order, say so in the plan.
- The README of an app that reads another app's data also says which options that data cannot be combined
  with and the format it expects; if that rules out a combination, say so in the plan.
- Check each intermediate's measured properties against the limits of every later stage before running it;
  an earlier stage can produce something a later one cannot take.
- A data file passed between apps must describe exactly the frames the consumer will read: the same video
  file, with no trimming, re-encoding or frame-rate change in between. Validate its record count and indices
  against that video (`output-validation.md`) before the next stage.
- A stage that only writes data (tracking, detection, active speaker) changes no frames. Run it right
  before the stage that consumes its data, on exactly the file that stage will read, after any conversion
  of that file.
- Convert audio like video when an app cannot read it: the README states the channels, sample rate and
  format it accepts. Never invent a track or file an app needs (for example a per-speaker track or a
  diarization file); ask for it.
- When a stage drives the picture from an audio file, the finished video keeps that audio, not the input's
  original track. If the video and audio lengths differ, the app's README lists how it can stop, extend or
  loop; choose one in the plan.
- Audio can only be re-attached when the total duration is unchanged (`output-validation.md`); if a stage
  changes the duration, tell the user before running.
- Within one kind, prefer the order that processes fewer or smaller frames.
- If two orders give visibly different results, let the user choose, with a recommendation.

## Conversions

Use `ffmpeg` for conversions between stages and for finishing; if it is not installed, follow the `ffmpeg`
rule in SKILL.md's Requirements. Tell the user when a conversion re-encodes, and get the user's approval
before anything that drops or repeats frames. Some helpers replace an existing output file, so give every
helper an output name that does not exist yet.

## Intermediate files

- Write them under `<run folder>/intermediate/`, named `<NN>_<effect>.<ext>` in stage order.
- Validate each one (`output-validation.md`) before the next stage reads it.
- Prefer a lossless intermediate when an app documents one and the platform can write and read it;
  otherwise tell the user that each lossy stage loses a little quality.
- The build's video writer can override the codec option: confirm the codec on an earlier output before
  relying on a lossless intermediate.
- Estimate their size first, and ask before writing tens of gigabytes.

## Failures and cleanup

- Stop at the first failed stage and run nothing that depends on it. Keep the intermediates and logs; they
  are the evidence for ai4m-ar-sdk-troubleshoot.
- Report the failed stage, the completed stages with their validated outputs, and the stages not run. Never
  call a partial chain complete.
- After a fix, resume from the failed stage with the validated intermediates, unless the fix changes an
  earlier stage.
- When the final output validates, clean up as the Report step in SKILL.md says.
