#pragma once

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::iluvatar {

// Execute one regular or strided-batched GEMM through the Iluvatar BLAS
// implementation. GemmParams is the backend-neutral framework contract.
void Gemm(Device device, GemmParams params);

} // namespace infini_train::kernels::iluvatar
