// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Synthetic eval fixture: a minimal video-call pipeline stage. Frames arrive already decoded as BGRA, 8 bits per
// channel, in GPU memory allocated with cudaMallocPitch, on the pipeline's own CUDA stream. Resolution is fixed per
// call (1280x720). The overlay draws rectangles that the analysis stage reports.
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

struct Rect {
  float x, y, w, h;
};

struct GpuFrame {
  void* pixels = nullptr;  // device pointer, BGRA8 chunky
  size_t pitch = 0;        // bytes per row, from cudaMallocPitch
  int width = 0, height = 0;
};

class Overlay {
 public:
  void SetRects(const std::vector<Rect>& rects) { rects_ = rects; }
  void Draw(GpuFrame& frame, cudaStream_t stream);  // implemented elsewhere

 private:
  std::vector<Rect> rects_;
};

class PipelineStage {
 public:
  explicit PipelineStage(cudaStream_t stream) : stream_(stream) {}

  // Called once per decoded frame, in order, for one call (one video stream).
  void OnFrame(GpuFrame& frame) {
    std::vector<Rect> rects = Analyze(frame);  // TODO: face boxes go here
    overlay_.SetRects(rects);
    overlay_.Draw(frame, stream_);
  }

 private:
  std::vector<Rect> Analyze(const GpuFrame& /*frame*/) { return {}; }

  cudaStream_t stream_;
  Overlay overlay_;
};
