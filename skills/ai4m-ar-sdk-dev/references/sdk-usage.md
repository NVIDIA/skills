# Using the SDK API

Open this before writing setup or per-frame code, and when reviewing SDK code. Signatures and constants come
from the installed headers; property keys, the accessor for each key and the call order for each feature
come from its sample (`references/finding-ground-truth.md`). This file holds only the rules the headers and
samples do not state plainly.

## Before coding: questions for each feature

Answer these from the feature's header, its sample and its documentation page, and put the answers in the
plan:

1. **Inputs and outputs:** which inputs and outputs the sample binds, which image formats (from the
   sample's `NvCVImage_Alloc` calls), and how many elements each output array needs: which size does the
   sample read back after `Load` (number of points, maximum boxes), and by how many faces, people or batch
   entries is it multiplied?
2. **State:** does it keep state across frames (the sample's temporal setting for video), and how does the
   sample start a new video or react to a scene cut (a new-shot input, a reset call, a flush, or a new
   handle)? Reset it at every scene cut the way the sample does.
3. **Order:** are images bound before or after `Load`, which parameters must be set before `Load`, and
   which changes (resolution, format or a parameter) need a new `Load`?
4. **Calls per frame:** does every `Run` produce a result for the frame just passed in, or is the output
   delayed (a ready flag, a number of initial frames, a flush at the end of the stream)? Read each result
   before the next `Run` overwrites it. If the sample sets per-frame inputs (boxes, audio, regions) again
   for every frame, do the same, even if the buffers did not change.
5. **Extra inputs:** does it need boxes or landmarks from another feature or the user's tracker, audio
   frames or camera parameters, and where do they come from? Does it run detection itself when they are not
   supplied?
6. **Output validity:** is any part of the output valid only under a condition (only the entries a box list
   marks as valid, only when a ready flag is set, only above the confidence threshold the sample applies)?
7. **Limits:** input resolution, number of faces or people, and platform notes (the app's README, the
   samples' CMake warnings and the feature's page in the AR SDK documentation).

## Always

- **Lifecycle:** create → set → `Load` (once per configuration, never per frame) → read sizes and bind
  inputs and outputs → per frame: transfer in, set per-frame inputs, `Run`, synchronize, read results →
  teardown: destroy each feature handle, then free the buffers that were bound to it, then destroy the CUDA
  stream only if this code created it (a stream borrowed from the caller stays the caller's). Samples differ
  in teardown order; this order never frees memory a live handle still points to.
- **Binding is by pointer:** the feature reads inputs from and writes outputs into the images, structures and
  arrays you bound with `NvAR_SetObject` and the array setters, at every `Run`. Keep each one allocated and in
  place until the last `Run` that uses it, and bind it again after anything that can move it (reallocating,
  resizing a `std::vector`, swapping buffers).
- **Keys are strings:** a misspelled key, a key the feature does not accept and a wrong accessor all
  compile and only fail when the set or get call runs.
- **`NvAR_SetObject` takes the size of one element:** for an image pass `sizeof(NvCVImage)`, for a box list
  the size of the box-list structure, and for an output array the size of one array element, not of the
  whole array. The array setters (`NvAR_SetF32Array`, `NvAR_SetU32Array`) take an element count; pass the
  real count as the samples do. A wrong size may not be reported by any status, so read every size when
  reviewing code.
- **Box lists:** the application sets the array pointer and its capacity; the feature writes how many
  entries are valid. Read only that many.
- **Check every call** that returns `NvCV_Status`, including every `Set` (a `Set` can reject an unknown
  key, the wrong accessor or an out-of-range value); report a failure with the call name, its numeric
  status and `NvCV_GetErrorStringFromCode(status)`. If you reuse one of the samples' check macros, keep the
  assignment inside its argument (`err = …`): some only jump to cleanup and do not store the status, some
  replace it with an application error code, and a few sample calls go unchecked. A rejected set or bind
  usually shows up again at `Run` as a missing input: report the first call that failed. Tolerate a specific
  status only at the one call where it is expected (for example an end-of-sequence status while flushing a
  delayed output), and log it.
- **Images:** take each feature's pixel format, component type, layout and memory space from its sample.
  Allocate every buffer once, outside the frame loop, including one persistent staging buffer per CUDA
  stream, passed to every transfer on that stream. Wrap memory you already own with `NvCVImage_Init`,
  giving its real pixel format and `pitch`: memory in RGB order is wrapped as RGB, and the transfer into
  the feature's image reorders the channels. OpenCV color frames are BGR or BGRA, not RGB.
- **`NvCVImage_Transfer`** converts only the format, component type, layout and memory-space combinations
  listed in its header comment; it does not resize, so allocate the destination at the size you need. Its
  `scale` applies only when exactly one side is floating point. To normalize integer pixels to [0, 1],
  pass `1/max` going in and `max` coming out (`max` is 255 for 8-bit, 65535 for 16-bit); otherwise pass
  `1`. The range a float input expects comes from its sample.
- **Reading on the host:** results the feature writes and images transferred to CPU memory: synchronize
  first with `NvAR_CudaStreamSynchronize` (after `Run` and after the transfer), then copy row by row using
  `pitch`.
- **Model folder:** set it with the model-folder key before `Load` (`references/project-setup.md`). The SDK
  falls back to an environment variable when it is not set (the AR SDK documentation, Environment
  Variables); do not rely on that in shipped code.

## Only if your integration needs it

- **Several video streams at once (batching):** the local sample apps process one video per feature
  handle; the Triton client apps show batching with one state object per video and
  `utils/batchUtilities.*`. Plan local batching only if the feature's properties page documents it;
  otherwise use one handle per video and say so in the plan.
- **Chained features or an existing pipeline:** bind one feature's output structure as the next feature's
  input (for example detected boxes as the boxes input of the next feature), and keep every feature and its
  transfers on the pipeline's existing CUDA stream and buffers rather than creating new ones. Run
  asynchronously if it helps, and synchronize once before the host reads, reuses or frees a buffer.
- **Delayed outputs:** keep the input frames in a queue and pair each ready result with the oldest waiting
  frame; at the end of the stream set the flush input and keep calling `Run` until the feature reports that
  it is drained, as the sample does.
- **Several GPUs or threads:** choose the GPU once before creating features, as the AR SDK documentation
  ("Using Multiple GPUs") shows, and make the feature's GPU current on the calling thread before allocating
  its images and before its `Load`, `Transfer` and `Run` (`NVCV_ERR_WRONGGPU` means it was not); do not call
  one feature handle from two threads at once.
- **YUV input:** set the image's `colorspace` before transferring.
- **Logging:** call `NvAR_ConfigureLogger` once at start-up, before creating features, as the samples do;
  `utils/nvCVLoggerExamples.*` shows callback loggers.
- **Windows on Arm:** set the model-cache keys the sample sets, before `Load`.
- **Triton (server-based) inference, Linux only:** read the samples' Triton client apps. They create the
  feature through a server connection, set the batch size and the state objects before every `Run`, wait
  for the server after it, and release a video's state object just before that video's last `Run`. Setting
  up the Triton server belongs to ai4m-ar-sdk-setup.
