#include <cublas_v2.h>

#include "kernels/common/gemm.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"

#include "common/common_iluvatar.h"
#include "runtime/iluvatar_runtime_common.h"

namespace infini_train::kernels::iluvatar {
namespace {

cublasOperation_t ToCublasOperation(GemmTranspose transpose) {
    switch (transpose) {
    case GemmTranspose::kNoTranspose:
        return CUBLAS_OP_N;
    case GemmTranspose::kTranspose:
        return CUBLAS_OP_T;
    default:
        LOG(FATAL) << "Iluvatar Gemm: unsupported transpose flag " << static_cast<int>(transpose);
        return CUBLAS_OP_N;
    }
}

cudaDataType_t ToCudaDataType(DataType dtype) {
    switch (dtype) {
    case DataType::kFLOAT32:
        return CUDA_R_32F;
    case DataType::kBFLOAT16:
        return CUDA_R_16BF;
    default:
        LOG(FATAL) << "Iluvatar Gemm: unsupported DataType " << static_cast<int>(dtype);
        return CUDA_R_32F;
    }
}

void CheckGemmParams(const GemmParams &params) {
    CHECK_GE(params.m, 0) << "Iluvatar Gemm: m must be non-negative";
    CHECK_GE(params.n, 0) << "Iluvatar Gemm: n must be non-negative";
    CHECK_GE(params.k, 0) << "Iluvatar Gemm: k must be non-negative";
    CHECK_GE(params.batch_count, 0) << "Iluvatar Gemm: batch_count must be non-negative";

    if (params.batch_count == 1) {
        DCHECK_EQ(params.stride_a, 0LL);
        DCHECK_EQ(params.stride_b, 0LL);
        DCHECK_EQ(params.stride_c, 0LL);
    } else if (params.batch_count > 1) {
        CHECK_GE(params.stride_a, 0LL) << "Iluvatar Gemm: stride_a must be non-negative";
        CHECK_GE(params.stride_b, 0LL) << "Iluvatar Gemm: stride_b must be non-negative";
        CHECK_GE(params.stride_c, 0LL) << "Iluvatar Gemm: stride_c must be non-negative";
    }
}

} // namespace

void Gemm(Device device, GemmParams params) {
    CHECK(device.type() == Device::DeviceType::kPrivateUse1)
        << "Iluvatar Gemm expects PrivateUse1 device, but got type=" << static_cast<int>(device.type());
    CheckGemmParams(params);

    // A zero-sized output has no memory side effects. Avoid passing null
    // pointers to vendor BLAS for this valid framework edge case.
    if (params.m == 0 || params.n == 0 || params.batch_count == 0) {
        return;
    }

    auto *blas = dynamic_cast<core::iluvatar::IluvatarBlasHandle *>(
        core::GetDeviceGuardImpl(device.type())->GetBlasHandle(device));
    CHECK_NOTNULL(blas);

    const cublasOperation_t trans_a = ToCublasOperation(params.trans_a);
    const cublasOperation_t trans_b = ToCublasOperation(params.trans_b);
    const cudaDataType_t type_a = ToCudaDataType(params.input_dtype);
    const cudaDataType_t type_b = ToCudaDataType(params.input_dtype);
    const cudaDataType_t type_c = ToCudaDataType(params.output_dtype);

    // CoreX 1.2.0 takes cudaDataType_t for the compute type in both APIs.
    constexpr cudaDataType_t kComputeType = CUDA_R_32F;
    const auto handle = blas->cublas_handle();
    const auto single = [&](const void *a, const void *b, void *c) {
        ILUVATAR_CUBLAS_CHECK(cublasGemmEx(handle, trans_a, trans_b, params.m, params.n, params.k, &params.alpha, a,
                                          type_a, params.lda, b, type_b, params.ldb, &params.beta, c, type_c,
                                          params.ldc, kComputeType, CUBLAS_GEMM_DEFAULT));
    };
    if (params.batch_count == 1) {
        single(params.A, params.B, params.C);
        return;
    }

    const auto status = cublasGemmStridedBatchedEx(
        handle, trans_a, trans_b, params.m, params.n, params.k, &params.alpha, params.A, type_a, params.lda,
        params.stride_a, params.B, type_b, params.ldb, params.stride_b, &params.beta, params.C, type_c, params.ldc,
        params.stride_c, params.batch_count, kComputeType, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_NOT_SUPPORTED || params.input_dtype != DataType::kBFLOAT16
        || params.output_dtype != DataType::kFLOAT32) {
        ILUVATAR_CUBLAS_CHECK(status);
        return;
    }

    // CoreX 1.2.0 can reject batched BF16 products with FP32 gradients
    // while accepting each matrix on the same handle. Strides count elements.
    const auto *a = static_cast<const BF16 *>(params.A);
    const auto *b = static_cast<const BF16 *>(params.B);
    auto *c = static_cast<float *>(params.C);
    for (int i = 0; i < params.batch_count; ++i) {
        single(a + i * params.stride_a, b + i * params.stride_b, c + i * params.stride_c);
    }
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, Gemm, infini_train::kernels::iluvatar::Gemm)

} // namespace infini_train::kernels::iluvatar
