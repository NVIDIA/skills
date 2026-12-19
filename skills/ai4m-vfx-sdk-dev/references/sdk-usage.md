# Using the SDK API

Open this before writing setup or per-frame code, and when reviewing SDK code. Signatures, selector names
and values come from the installed headers; the call order for each effect comes from its sample. This file
holds only the rules the headers and samples do not state plainly.

## Before coding: questions for each effect

Answer these from the effect's feature header and its sample, and put the answers in the plan:

1. **Inputs and outputs:** how many, which formats (from the sample's `NvCVImage_Alloc` calls), and whether
   the output size is set by the output buffer. If it is, which sizes or ratios are allowed?
2. **State:** does it keep state across frames, and how does the sample hold and reset it (a state object
   per video stream, or an effect parameter)? Reset it at every scene cut.
3. **Order:** are images bound before or after `Load`, which parameters must be set before `Load`, and
   which changes (resolution, format or a parameter) need a new `Load`?
4. **Calls per frame:** one `Run` per input, or several (one per generated output)? Read each output before
   the next `Run`. If the sample binds the inputs again for every new frame or frame pair, do the same,
   even if the buffers did not change.
5. **Extra inputs:** does it need a matte, an environment map or a second frame, and where does that come
   from?
6. **Output validity:** is any part of the output valid only after another step (compositing, packaging)?
7. **Limits:** minimum or maximum sizes, supported ratios and platform notes (the samples README and the
   effect's page in the VFX SDK documentation).

## Always

- **Lifecycle:** create → set → `Load` (once per configuration, never per frame) → per frame: transfer in,
  `Run`, transfer out → teardown: deallocate state objects while the effect still exists, destroy the
  effect, then free images.
- **`SetImage` copies the image descriptor, not the pixels:** the descriptor may be temporary, but the
  pixel buffer must stay allocated until the last `Run` that uses it has finished.
- **Check every call** that returns `NvCV_Status`, including every `Set` (a `Set` can reject an unknown
  selector, the wrong type or an out-of-range value); report a failure with the call name, its numeric
  status and `NvCV_GetErrorStringFromCode(status)`. If you reuse the samples' check macro, keep the
  assignment inside its argument (`err = …`): the macro only jumps to cleanup and does not store the
  status. Tolerate a specific status only at the one call where it is expected, and log it.
- **Images:** take each effect's pixel format, component type, layout and memory space from its sample.
  Allocate every buffer once, outside the frame loop, including one persistent staging buffer per CUDA
  stream, passed to every transfer on that stream. Wrap memory you already own with `NvCVImage_Init` and
  its real `pitch`; OpenCV color frames are BGR or BGRA, not RGB.
- **`NvCVImage_Transfer`** converts only the format, component type, layout and memory-space combinations
  listed in its header comment; it does not resize, so allocate the destination at the size you need. Its
  `scale` applies only when exactly one side is floating point. To normalize integer pixels to [0, 1],
  pass `1/max` going in and `max` coming out (`max` is 255 for 8-bit, 65535 for 16-bit); otherwise pass
  `1`. The range a float effect expects comes from its sample.
- **Reading on the host:** synchronize first with `NvVFX_CudaStreamSynchronize`, then copy row by row using
  `pitch`.

## Only if your integration needs it

- **Several video streams at once (batching):** read the batch apps and `utils/batchUtilities.*`; whether
  a batch may hold two frames of one video stream differs by effect, so check that effect's batch app.
- **Chained effects or an existing pipeline:** bind one effect's output image as the next effect's input
  (for example a matte as a matte input), and keep every effect and its transfers on the pipeline's
  existing CUDA stream and buffers rather than creating new ones. Run asynchronously if it helps, and
  synchronize once before the host reads, reuses or frees a buffer.
- **Several GPUs or threads:** make the effect's GPU current on the calling thread before its `Load`,
  `Transfer` and `Run` (`NVCV_ERR_WRONGGPU` means it was not); do not call one effect handle from two
  threads at once.
- **YUV input:** set the image's `colorspace` before transferring.
- **Triton (server-based) inference:** read the samples' Triton client apps and the `NV_ENABLE_TRITON`
  section of `nvVideoEffects.h`; setting up the Triton server belongs to ai4m-vfx-sdk-setup.
