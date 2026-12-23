#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <glog/logging.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "common/broadcast.cuh"
#include "kernels/common/gemm.h"

namespace infini_train::kernels::iluvatar {
namespace {

using common::iluvatar::CheckedNumel;
constexpr auto kDevice = Device::DeviceType::kPrivateUse1;

enum class Product { Forward, GradInput, GradOther };

void CheckTensor(const std::shared_ptr<Tensor> &tensor) {
    CHECK(tensor && tensor->GetDevice().type() == kDevice) << "Matmul requires an Iluvatar tensor";
    CHECK(tensor->IsContiguous()) << "Matmul requires contiguous tensors";
    CHECK(tensor->Dtype() == DataType::kFLOAT32 || tensor->Dtype() == DataType::kBFLOAT16)
        << "Matmul supports FP32 and BF16";
    CHECK_GE(tensor->Dims().size(), 2U) << "Matmul requires at least two dimensions";
    CHECK_EQ(tensor->NumElements(), static_cast<size_t>(CheckedNumel(tensor->Dims())));
}

// All three products are op(left) @ op(right) in row-major storage.
// c90338c requires every batch axis to match, even when their products agree.
std::shared_ptr<Tensor> MatmulImpl(std::shared_ptr<Tensor> left, std::shared_ptr<Tensor> right, Product product,
                                   const std::vector<int64_t> *saved_dims = nullptr) {
    CheckTensor(left);
    CheckTensor(right);
    const Device device = left->GetDevice();
    CHECK(device == right->GetDevice()) << "Matmul device mismatch";
    if (product == Product::Forward) {
        CHECK(left->Dtype() == right->Dtype()) << "Matmul expects matching input dtypes";
    }

    const auto &a = left->Dims();
    const auto &b = right->Dims();
    CHECK_EQ(a.size(), b.size()) << "Matmul rank mismatch";
    const size_t row = a.size() - 2;
    const size_t col = a.size() - 1;
    int batches = 1;
    for (size_t i = 0; i < row; ++i) {
        CHECK_EQ(a[i], b[i]) << "Matmul batch mismatch at axis " << i;
        batches *= a[i]; // CheckedNumel has checked every prefix against the framework int limit.
    }

    const bool transpose_left = product == Product::GradOther;
    const bool transpose_right = product == Product::GradInput;
    const int64_t m = a[transpose_left ? col : row];
    const int64_t k = a[transpose_left ? row : col];
    const int64_t n = b[transpose_right ? row : col];
    CHECK_EQ(k, b[transpose_right ? col : row]) << "Matmul contraction dimensions must match";

    auto dims = a;
    dims[row] = m;
    dims[col] = n;
    const int count = CheckedNumel(dims);
    if (saved_dims) {
        CHECK(dims == *saved_dims) << "Matmul gradient shape differs from the saved input shape";
    }

    // Match Linear and MACA: autocast saves the operands at compute precision
    // and backward returns FP32 gradients to the original FP32 graph.
    const auto compute_dtype = product == Product::GradInput ? right->Dtype() : left->Dtype();
    const auto output_dtype = product == Product::Forward ? compute_dtype : DataType::kFLOAT32;
    core::DeviceGuard guard(device);
    auto output = std::make_shared<Tensor>(dims, output_dtype, device);
    if (count == 0) {
        return output;
    }
    if (k == 0) {
        output->Fill(0.0F);
        return output;
    }

    // Only the upstream gradient can differ from the saved operand's dtype.
    // Keep the converted tensor alive through the BLAS call.
    if (left->Dtype() != compute_dtype) {
        left = std::make_shared<Tensor>(left->To(compute_dtype));
    }
    if (right->Dtype() != compute_dtype) {
        right = std::make_shared<Tensor>(right->To(compute_dtype));
    }

    // Column-major cuBLAS sees C^T = op(right)^T @ op(left)^T. Leading
    // dimensions are the stored row widths, including for transposed operands.
    // Strides are in elements. A single matrix must use three zero strides.
    const bool batched = batches > 1;
    const GemmParams params{
        .trans_a = transpose_right ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
        .trans_b = transpose_left ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
        .m = static_cast<int>(n),
        .n = static_cast<int>(m),
        .k = static_cast<int>(k),
        .A = right->DataPtr(),
        .lda = static_cast<int>(right->Dims().back()),
        .B = left->DataPtr(),
        .ldb = static_cast<int>(left->Dims().back()),
        .C = output->DataPtr(),
        .ldc = static_cast<int>(n),
        .batch_count = batches,
        .stride_a = batched ? k * n : 0,
        .stride_b = batched ? m * k : 0,
        .stride_c = batched ? m * n : 0,
        .input_dtype = compute_dtype,
        .output_dtype = output_dtype,
    };
    Dispatcher::Instance().Call<void>({kDevice, "Gemm"}, device, params);
    return output;
}

} // namespace

std::shared_ptr<Tensor> MatmulForward(std::shared_ptr<Tensor> input, std::shared_ptr<Tensor> other) {
    return MatmulImpl(std::move(input), std::move(other), Product::Forward);
}

std::shared_ptr<Tensor> MatmulBackwardInput(std::shared_ptr<Tensor> other, std::shared_ptr<Tensor> grad_output,
                                           std::vector<int64_t> input_dims) {
    // dX = dY @ W^T
    return MatmulImpl(std::move(grad_output), std::move(other), Product::GradInput, &input_dims);
}

std::shared_ptr<Tensor> MatmulBackwardOther(std::shared_ptr<Tensor> input, std::shared_ptr<Tensor> grad_output,
                                           std::vector<int64_t> other_dims) {
    // dW = X^T @ dY
    return MatmulImpl(std::move(input), std::move(grad_output), Product::GradOther, &other_dims);
}

REGISTER_KERNEL(kDevice, MatmulForward, infini_train::kernels::iluvatar::MatmulForward)
REGISTER_KERNEL(kDevice, MatmulBackwardInput, infini_train::kernels::iluvatar::MatmulBackwardInput)
REGISTER_KERNEL(kDevice, MatmulBackwardOther, infini_train::kernels::iluvatar::MatmulBackwardOther)

} // namespace infini_train::kernels::iluvatar
