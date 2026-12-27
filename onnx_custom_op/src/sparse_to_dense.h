#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// Scatter sparse voxel features into a dense tensor.
//   features : [N, C] float32 (device)
//   indices  : [N, 4] int32  (batch, z, y, x) (device)
//   dense    : [B, C, D, H, W] float32 (device), zero-initialized on `stream`
//                then scattered with out-of-bounds indices skipped.
extern "C" cudaError_t spconv_custom_sparse_to_dense_launch(
    const float* features,
    const int32_t* indices,
    float* dense,
    int64_t N,
    int64_t C,
    int64_t B,
    int64_t D,
    int64_t H,
    int64_t W,
    cudaStream_t stream);
