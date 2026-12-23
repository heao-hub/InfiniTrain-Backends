#pragma once

#include <cuda_runtime.h>

#include "common/kernel_helper.cuh"

namespace infini_train::common::iluvatar {

// All threads in a one-dimensional block participate, including idle lanes.
// The scratch array has one FP32 entry per thread.
template <bool UseMax, int Threads> __device__ float BlockReduce(float value, float (&scratch)[Threads]) {
    static_assert(Threads > 0 && (Threads & (Threads - 1)) == 0);
    const int tid = threadIdx.x;
    scratch[tid] = value;
    __syncthreads();
    for (int step = Threads / 2; step > 0; step >>= 1) {
        if (tid < step) {
            const float other = scratch[tid + step];
            scratch[tid] = UseMax ? Max(scratch[tid], other) : Add(scratch[tid], other);
        }
        __syncthreads();
    }
    const float result = scratch[0];
    __syncthreads(); // All lanes must read the result before scratch is reused.
    return result;
}

} // namespace infini_train::common::iluvatar
