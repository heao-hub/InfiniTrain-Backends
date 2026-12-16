#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

namespace infini_train::common::iluvatar {

// Runtime and library call checks used by this backend implementation.
#define ILUVATAR_CUDA_CHECK(call)                                                                                   \
    do {                                                                                                            \
        cudaError_t _iluvatar_status = (call);                                                                      \
        if (_iluvatar_status != cudaSuccess) {                                                                      \
            LOG(FATAL) << "Iluvatar runtime error: " << cudaGetErrorString(_iluvatar_status) << " at " << __FILE__ \
                       << ":" << __LINE__;                                                                          \
        }                                                                                                           \
    } while (0)

#define ILUVATAR_CUBLAS_CHECK(call)                                                                               \
    do {                                                                                                          \
        cublasStatus_t _iluvatar_blas_status = (call);                                                            \
        if (_iluvatar_blas_status != CUBLAS_STATUS_SUCCESS) {                                                     \
            LOG(FATAL) << "Iluvatar BLAS error: " << cublasGetStatusString(_iluvatar_blas_status) << " at "    \
                       << __FILE__ << ":" << __LINE__;                                                          \
        }                                                                                                         \
    } while (0)

} // namespace infini_train::common::iluvatar
