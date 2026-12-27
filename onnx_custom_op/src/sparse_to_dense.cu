#include "sparse_to_dense.h"

#include <cstdint>

namespace {

__global__ void sparse_to_dense_kernel(
    const float* __restrict__ features,
    const int32_t* __restrict__ indices,
    float* __restrict__ dense,
    int64_t total,   // N * C
    int64_t C,
    int64_t B,
    int64_t D,
    int64_t H,
    int64_t W) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) {
        return;
    }
    const int64_t voxel = tid / C;
    const int64_t c = tid % C;
    const int32_t b = indices[voxel * 4 + 0];
    const int32_t z = indices[voxel * 4 + 1];
    const int32_t y = indices[voxel * 4 + 2];
    const int32_t x = indices[voxel * 4 + 3];
    if (b < 0 || b >= B || z < 0 || z >= D || y < 0 || y >= H || x < 0 || x >= W) {
        return;
    }
    const int64_t out_idx =
        (((static_cast<int64_t>(b) * C + c) * D + z) * H + y) * W + x;
    dense[out_idx] = features[tid];
}

}  // namespace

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
    cudaStream_t stream) {
    if (N <= 0 || C <= 0 || B <= 0 || D <= 0 || H <= 0 || W <= 0) {
        return cudaSuccess;
    }
    const size_t dense_elems = static_cast<size_t>(B) * static_cast<size_t>(C) *
                               static_cast<size_t>(D) * static_cast<size_t>(H) *
                               static_cast<size_t>(W);
    cudaError_t err = cudaMemsetAsync(dense, 0, dense_elems * sizeof(float), stream);
    if (err != cudaSuccess) {
        return err;
    }

    const int64_t total = N * C;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    sparse_to_dense_kernel<<<blocks, threads, 0, stream>>>(
        features, indices, dense, total, C, B, D, H, W);
    return cudaGetLastError();
}
