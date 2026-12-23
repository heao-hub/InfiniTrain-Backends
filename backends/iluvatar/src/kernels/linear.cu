#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "common/common_iluvatar.h"
#include "common/kernel_helper.cuh"
#include "kernels/common/gemm.h"
#include "runtime/iluvatar_dispatch.h"
#include "runtime/iluvatar_runtime_common.h"

namespace infini_train::kernels::iluvatar {
namespace {

constexpr int kThreads = 256;

int64_t FlattenBatch(const std::vector<int64_t> &dims) {
    CHECK_GE(dims.size(), 2);
    return std::accumulate(dims.rbegin() + 1, dims.rend(), int64_t{1}, std::multiplies<int64_t>{});
}

int ToInt(int64_t value, const char *name) {
    CHECK_GE(value, 0) << "Iluvatar Linear: " << name << " must be non-negative";
    CHECK_LE(value, static_cast<int64_t>(std::numeric_limits<int>::max()))
        << "Iluvatar Linear: " << name << " exceeds the GEMM int range";
    return static_cast<int>(value);
}

cudaStream_t GetIluvatarStream(Device device) {
    auto *stream = dynamic_cast<core::iluvatar::IluvatarStream *>(
        core::GetDeviceGuardImpl(device.type())->GetStream(device));
    CHECK_NOTNULL(stream);
    return stream->cuda_stream();
}

void CheckLinearDtype(DataType dtype, const char *context) {
    CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16)
        << context << " supports only float32 and bfloat16, got " << kDataTypeToDesc.at(dtype);
}

DataType BackwardOutputDtype(DataType compute_dtype) {
    CheckLinearDtype(compute_dtype, "Iluvatar Linear backward");
    return compute_dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32 : compute_dtype;
}

template <typename T>
__global__ void BiasCopyKernel(T *output, const T *bias, int64_t batch, int64_t out_features) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t count = batch * out_features;
    if (index < count) {
        output[index] = bias[index % out_features];
    }
}

template <typename T>
__global__ void ReduceRowsKernel(const T *input, float *output, int64_t rows, int64_t cols) {
    __shared__ float partial[kThreads];
    const int col = blockIdx.x;
    float local = 0.0F;
    for (int64_t row = threadIdx.x; row < rows; row += blockDim.x) {
        local += common::iluvatar::ToFloat(input[row * cols + col]);
    }
    partial[threadIdx.x] = local;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        output[col] = partial[0];
    }
}

void CopyBias(const std::shared_ptr<Tensor> &output, const std::shared_ptr<Tensor> &bias, int64_t batch,
              int64_t out_features, cudaStream_t stream) {
    const int64_t count = batch * out_features;
    if (count == 0) {
        return;
    }
    const dim3 block(kThreads);
    const dim3 grid(static_cast<unsigned int>((count + kThreads - 1) / kThreads));
    core::iluvatar::DispatchIluvatarFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        output->Dtype(),
        [=]<typename T>() {
            BiasCopyKernel<T><<<grid, block, 0, stream>>>(static_cast<T *>(output->DataPtr()),
                                                           static_cast<const T *>(bias->DataPtr()), batch,
                                                           out_features);
            ILUVATAR_CUDA_CHECK(cudaGetLastError());
        },
        "Iluvatar Linear bias copy");
}

void CallGemm(Device device, GemmParams params) {
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, params);
}

} // namespace

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
                                      bool transpose, const std::shared_ptr<Tensor> &bias) {
    CHECK(input && weight);
    CHECK_GE(input->Dims().size(), 2);
    CHECK_EQ(weight->Dims().size(), 2);
    CHECK(input->IsContiguous()) << "Iluvatar Linear requires contiguous input";
    CHECK(weight->IsContiguous()) << "Iluvatar Linear requires contiguous weight";
    CHECK(input->GetDevice() == weight->GetDevice());
    CHECK(input->Dtype() == weight->Dtype())
        << "Iluvatar Linear input/weight dtype mismatch: input=" << static_cast<int>(input->Dtype())
        << " weight=" << static_cast<int>(weight->Dtype());
    CheckLinearDtype(input->Dtype(), "Iluvatar LinearForward");

    const int64_t batch = FlattenBatch(input->Dims());
    const int64_t in_features = input->Dims().back();
    const auto &weight_dims = weight->Dims();
    CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);
    const int64_t out_features = weight_dims[transpose ? 0 : 1];

    if (bias) {
        CHECK(bias->GetDevice() == input->GetDevice());
        CHECK(bias->Dtype() == input->Dtype())
            << "Iluvatar Linear bias/input dtype mismatch: bias=" << static_cast<int>(bias->Dtype())
            << " input=" << static_cast<int>(input->Dtype());
        CHECK(bias->Dims() == std::vector<int64_t>{out_features})
            << "Iluvatar Linear bias must have one dimension of size out_features";
        CHECK(bias->IsContiguous()) << "Iluvatar Linear requires contiguous bias";
    }

    const Device device = input->GetDevice();
    auto output_dims = input->Dims();
    output_dims.back() = out_features;
    auto output = std::make_shared<Tensor>(output_dims, input->Dtype(), device);

    const int m = ToInt(out_features, "out_features");
    const int n = ToInt(batch, "batch");
    const int k = ToInt(in_features, "in_features");
    const float beta = bias ? 1.0F : 0.0F;
    if (bias) {
        CopyBias(output, bias, batch, out_features, GetIluvatarStream(device));
    }
    if (batch == 0 || out_features == 0 || in_features == 0) {
        if (!bias && output->NumElements() != 0) {
            output->Fill(0.0F);
        }
        return output;
    }

    // cuBLAS is column-major. This is the same logical mapping used by the
    // CUDA and MACA providers: C = output^T, A = weight, B = input^T.
    CallGemm(device,
             GemmParams{
                 .trans_a = transpose ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
                 .trans_b = GemmTranspose::kNoTranspose,
                 .m = m,
                 .n = n,
                 .k = k,
                 .A = weight->DataPtr(),
                 .lda = transpose ? k : m,
                 .B = input->DataPtr(),
                 .ldb = k,
                 .C = output->DataPtr(),
                 .ldc = m,
                 .alpha = 1.0F,
                 .beta = beta,
                 .batch_count = 1,
                 .input_dtype = input->Dtype(),
                 .output_dtype = output->Dtype(),
             });
    return output;
}

std::shared_ptr<Tensor> LinearBackwardInput(const std::shared_ptr<Tensor> &weight,
                                            const std::shared_ptr<Tensor> &grad_output, bool transpose,
                                            int64_t in_features, int64_t out_features,
                                            const std::vector<int64_t> &input_dims) {
    CHECK(weight && grad_output);
    CHECK_GE(input_dims.size(), 2);
    CHECK_EQ(weight->Dims().size(), 2);
    CHECK(weight->GetDevice() == grad_output->GetDevice());
    CHECK_EQ(weight->Dims()[transpose ? 0 : 1], out_features);
    CHECK_EQ(weight->Dims()[transpose ? 1 : 0], in_features);
    CHECK_EQ(grad_output->Dims().back(), out_features);
    CHECK(weight->IsContiguous() && grad_output->IsContiguous());

    const DataType compute_dtype = weight->Dtype();
    CheckLinearDtype(compute_dtype, "Iluvatar LinearBackwardInput");
    const int64_t batch = FlattenBatch(input_dims);
    CHECK_EQ(FlattenBatch(grad_output->Dims()), batch);
    auto grad_output_promoted = grad_output->Dtype() == compute_dtype
                                    ? grad_output
                                    : std::make_shared<Tensor>(grad_output->To(compute_dtype));
    const DataType output_dtype = BackwardOutputDtype(compute_dtype);
    auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype, grad_output->GetDevice());
    if (batch == 0 || in_features == 0 || out_features == 0) {
        if (grad_input->NumElements() != 0) {
            grad_input->Fill(0.0F);
        }
        return grad_input;
    }

    const Device device = grad_output->GetDevice();
    CallGemm(device,
             GemmParams{
                 .trans_a = transpose ? GemmTranspose::kNoTranspose : GemmTranspose::kTranspose,
                 .trans_b = GemmTranspose::kNoTranspose,
                 .m = ToInt(in_features, "in_features"),
                 .n = ToInt(batch, "batch"),
                 .k = ToInt(out_features, "out_features"),
                 .A = weight->DataPtr(),
                 .lda = transpose ? ToInt(in_features, "in_features") : ToInt(out_features, "out_features"),
                 .B = grad_output_promoted->DataPtr(),
                 .ldb = ToInt(out_features, "out_features"),
                 .C = grad_input->DataPtr(),
                 .ldc = ToInt(in_features, "in_features"),
                 .alpha = 1.0F,
                 .beta = 0.0F,
                 .batch_count = 1,
                 .input_dtype = compute_dtype,
                 .output_dtype = output_dtype,
             });
    return grad_input;
}

std::shared_ptr<Tensor> LinearBackwardWeight(const std::shared_ptr<Tensor> &input,
                                             const std::shared_ptr<Tensor> &grad_output, bool transpose,
                                             int64_t in_features, int64_t out_features) {
    CHECK(input && grad_output);
    CHECK_GE(input->Dims().size(), 2);
    CHECK(input->GetDevice() == grad_output->GetDevice());
    CHECK_EQ(input->Dims().back(), in_features);
    CHECK_EQ(grad_output->Dims().back(), out_features);
    CHECK(input->IsContiguous() && grad_output->IsContiguous());

    const DataType compute_dtype = input->Dtype();
    CheckLinearDtype(compute_dtype, "Iluvatar LinearBackwardWeight");
    const int64_t input_batch = FlattenBatch(input->Dims());
    const int64_t batch = FlattenBatch(grad_output->Dims());
    CHECK_EQ(input_batch, batch);
    auto grad_output_promoted = grad_output->Dtype() == compute_dtype
                                    ? grad_output
                                    : std::make_shared<Tensor>(grad_output->To(compute_dtype));
    const DataType output_dtype = BackwardOutputDtype(compute_dtype);
    const Device device = grad_output->GetDevice();
    const std::vector<int64_t> weight_dims = transpose ? std::vector<int64_t>{out_features, in_features}
                                                       : std::vector<int64_t>{in_features, out_features};
    auto grad_weight = std::make_shared<Tensor>(weight_dims, output_dtype, device);
    if (batch == 0 || in_features == 0 || out_features == 0) {
        if (grad_weight->NumElements() != 0) {
            grad_weight->Fill(0.0F);
        }
        return grad_weight;
    }

    const void *a = transpose ? input->DataPtr() : grad_output_promoted->DataPtr();
    const void *b = transpose ? grad_output_promoted->DataPtr() : input->DataPtr();
    const int m = ToInt(transpose ? in_features : out_features, "weight gradient m");
    const int n = ToInt(transpose ? out_features : in_features, "weight gradient n");
    const int k = ToInt(batch, "batch");
    const int lda = ToInt(transpose ? in_features : out_features, "weight gradient lda");
    const int ldb = ToInt(transpose ? out_features : in_features, "weight gradient ldb");
    const int ldc = ToInt(transpose ? in_features : out_features, "weight gradient ldc");

    CallGemm(device,
             GemmParams{
                 .trans_a = GemmTranspose::kNoTranspose,
                 .trans_b = GemmTranspose::kTranspose,
                 .m = m,
                 .n = n,
                 .k = k,
                 .A = a,
                 .lda = lda,
                 .B = b,
                 .ldb = ldb,
                 .C = grad_weight->DataPtr(),
                 .ldc = ldc,
                 .alpha = 1.0F,
                 .beta = 0.0F,
                 .batch_count = 1,
                 .input_dtype = compute_dtype,
                 .output_dtype = output_dtype,
             });
    return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
    CHECK(grad_output);
    CHECK_GE(grad_output->Dims().size(), 2);
    CHECK_EQ(grad_output->Dims().back(), out_features);
    CHECK(grad_output->IsContiguous());
    const DataType compute_dtype = grad_output->Dtype();
    CheckLinearDtype(compute_dtype, "Iluvatar LinearBackwardBias");
    const int64_t batch = FlattenBatch(grad_output->Dims());
    auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{out_features},
                                              BackwardOutputDtype(compute_dtype), grad_output->GetDevice());
    if (batch == 0 || out_features == 0) {
        grad_bias->Fill(0.0F);
        return grad_bias;
    }

    const Device device = grad_output->GetDevice();
    const dim3 block(kThreads);
    const dim3 grid(static_cast<unsigned int>(ToInt(out_features, "out_features")));
    core::iluvatar::DispatchIluvatarFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        compute_dtype,
        [=]<typename T>() {
            ReduceRowsKernel<T><<<grid, block, 0, GetIluvatarStream(device)>>>(
                static_cast<const T *>(grad_output->DataPtr()), static_cast<float *>(grad_bias->DataPtr()), batch,
                out_features);
            ILUVATAR_CUDA_CHECK(cudaGetLastError());
        },
        "Iluvatar LinearBackwardBias");
    return grad_bias;
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LinearForward,
                infini_train::kernels::iluvatar::LinearForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LinearBackwardInput,
                infini_train::kernels::iluvatar::LinearBackwardInput)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LinearBackwardWeight,
                infini_train::kernels::iluvatar::LinearBackwardWeight)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LinearBackwardBias,
                infini_train::kernels::iluvatar::LinearBackwardBias)

} // namespace infini_train::kernels::iluvatar
