# Choosing an audio effect

Start with the user's goal, then confirm that the selected package contains the feature header,
library and matching model. Do not use a fixed feature list as proof of availability.

## Ask about the result

- Background noise: consider noise removal.
- Room reverberation: consider room echo removal. This is different from cancelling far-end
  playback.
- Both: inspect the combined noise and room echo removal feature.
- Other speakers: inspect Speaker Focus and its access and platform requirements.
- Degraded microphone speech: compare the available Studio Voice variants. High Quality is intended
  for offline post-processing; Low Latency targets interactive use. Ask if the goal is unclear.
- Higher sample rate: use only a documented audio super-resolution transition, not an arbitrary rate
  change.

Do not promise a perceptual improvement without listening or a suitable quality measurement.

## Check the selected effect

Read its public feature header, matching sample and effect guide for supported rates, frame sizes,
streams and options. Query loaded input and output sizes; Studio Voice HQ is not a universal 10-ms
effect. Confirm stream and delayed-stream restrictions before planning a batch.

For a built-in chain, use a declared chain selector and its documented order and rates. Every
stage's output rate must match the next input. Do not carry a standalone option into a chain without
support. Check whether the selected chain supports VAD and the requested denoiser version.

## Public 3.0 limits that change the choice

- Denoiser, dereverb and the combined `dereverb_denoiser` support 16 or 48 kHz.
  Denoiser targets background sounds such as fans, keyboard clicks and traffic. The guide warns
  that some noise can remain in the first 1–2 seconds; extreme vocal sounds may be lost, and very
  noisy speech (SNR below 5 dB) may be distorted. Do not promise perfect preservation.
- Speaker Focus is Early Access in this guide. It isolates the primary speaker in mono audio with
  up to four speakers, at 16 or 48 kHz. It is not a documented named-speaker/embedding selector.
- Studio Voice HQ uses six-second chunks for offline speech at 16 or 48 kHz: Linux config
  `frame_size 6000` is milliseconds, not a sample count. LL uses 48 kHz for
  interactive speech; the guide notes possible latency up to 110 ms and no real-time guarantee on
  lower-end GPUs. Neither variant supports multiple batches or delayed streams in the guide.
  Do not compare HQ and LL using average call time alone.
- Superres supports only 8→16 and 16→48 kHz here. It predicts higher-frequency content; it is not
  general resampling or a guarantee of recovering the original signal.
- The guide deprecates AEC and Voice Font. Room dereverb is not far-end acoustic echo cancellation;
  do not invent an AEC or voice-conversion route from a similar name.

## Supported built-in chains

The [3.0 chain list](https://docs.nvidia.com/maxine/afx/3.0.0/UseAFXInApps/CreateChainedAudioEffect.html)
is ordered. Check the selected header and both installed models before using it:

| First stage | Second stage | Final rate |
|---|---|---|
| Superres 8→16 kHz | Denoiser, dereverb or combined at 16 kHz | 16 kHz |
| Denoiser, dereverb or combined at 16 kHz | Superres 16→48 kHz | 48 kHz |
| Speaker Focus 16 kHz | Denoiser 16 kHz | 16 kHz |
| Speaker Focus 48 kHz | Denoiser 48 kHz | 48 kHz |

Use the combined feature for denoiser plus dereverb, rather than inventing a two-handle supported
chain. BNR 2.0 and ordinary VAD are not supported through the documented chaining API. A helper's
list of effect names is not proof that every pair or order is supported. Chained effects use
10-ms frames in the guide; query the actual loaded geometry.

## Companion assets and inputs

Read the selected feature's public header and matching sample's model/input setup before its
smoke test. Ordinary denoising uses its supported mono WAV. Studio Voice LL microphone profiles
need their matching companion profile model; a profile model is not a second recording.
Package-specific ENA needs declared public/sample support, its compatible companion model, and
the documented 48-kHz raw microphone/far-end layout with file-bound synchronization evidence,
or the Windows sample's zero reference for confirmed no playback.
Equal durations do not establish synchronization. Missing support, model, layout or timing evidence
blocks that mode; do not substitute another effect or invent companion audio.

## Optional modes

- Denoiser version and ordinary VAD are separate settings. Preserve an explicit VAD zero; omitting
  it may restore a helper default. Read the actual helper rather than copying another platform's
  defaults.
- Microphone profiles need the selected header, supported profile value and any companion model.
  Read names and IDs from that sample, not the NVIDIA Broadcast MCP schema.
- Echo Noise Aware VAD is separate from ordinary denoiser VAD. Check the feature declarations,
  companion model and synchronized microphone and far-end inputs. If they are absent, explain the
  limitation and ask about a supported alternative.
- When the SDK returns already gated audio, keep it unchanged. Diagnostic decisions do not authorize
  a second gate; missing decisions do not prove no speech.

Never invent a selector, feature header, chain or launcher option to fill a missing capability.

## References

- [AFX effect guide](https://docs.nvidia.com/maxine/afx/3.0.0/index.html)
- [Studio
  Voice](https://docs.nvidia.com/maxine/afx/3.0.0/AboutTheEffects/AboutStudioVoiceEffect.html)
- [Windows
  chaining](https://docs.nvidia.com/maxine/afx/3.0.0/WindowsAFXSDK/ChainMultipleEffects.html)
