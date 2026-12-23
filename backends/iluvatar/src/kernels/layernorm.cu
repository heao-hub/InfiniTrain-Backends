#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <tuple>
#include <vector>

#include <cuda_runtime.h>
#include <glog/logging.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "common/common_iluvatar.h"
#include "common/kernel_helper.cuh"
#include "runtime/iluvatar_runtime_common.h"

namespace infini_train::kernels::iluvatar {
namespace {

constexpr int kThreads = 256;
constexpr int64_t kMaxBlocks = 65535;

void CheckTensor(const std::shared_ptr<Tensor> &tensor, Device device, const char *name) {
    CHECK(tensor) << "Iluvatar LayerNorm: missing " << name;
    CHECK(tensor->GetDevice() == device) << "Iluvatar LayerNorm: device mismatch for " << name;
    CHECK(tensor->Dtype() == DataType::kFLOAT32) << "Iluvatar LayerNorm supports only FP32: " << name;
    CHECK(tensor->IsContiguous()) << "Iluvatar LayerNorm requires contiguous " << name;
}

// The pinned framework normalizes [B, S, C] over C. Affine vectors may be
// longer than C; their unused suffix must receive zero gradients.
int64_t CheckInputs(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &bias) {
    CHECK(input) << "Iluvatar LayerNorm: missing input";
    const auto device = input->GetDevice();
    CHECK(device.type() == Device::DeviceType::kPrivateUse1) << "Iluvatar LayerNorm requires PrivateUse1";
    CheckTensor(input, device, "input");
    CheckTensor(weight, device, "weight");
    CheckTensor(bias, device, "bias");
    CHECK_EQ(input->Dims().size(), 3) << "Iluvatar LayerNorm expects [B, S, C]";
    CHECK_EQ(weight->Dims().size(), 1);
    CHECK_EQ(bias->Dims().size(), 1);
    const auto &dims = input->Dims();
    CHECK_GE(dims[0], 0);
    CHECK_GE(dims[1], 0);
    CHECK_GT(dims[2], 0) << "Iluvatar LayerNorm requires a nonempty normalized dimension";
    CHECK_LE(dims[2], std::numeric_limits<int>::max());
    CHECK_GE(weight->Dims()[0], dims[2]);
    CHECK_GE(bias->Dims()[0], dims[2]);
    // Check products before computing allocation sizes and flattened offsets.
    if (dims[1] != 0) {
        CHECK_LE(dims[0], std::numeric_limits<int64_t>::max() / dims[1]);
    }
    const int64_t rows = dims[0] * dims[1];
    CHECK_LE(rows, std::numeric_limits<int64_t>::max() / dims[2]);
    CHECK_LE(static_cast<uint64_t>(rows * dims[2]), std::numeric_limits<size_t>::max() / sizeof(float));
    return rows;
}

cudaStream_t GetIluvatarStream(Device device) {
    auto *stream
        = dynamic_cast<core::iluvatar::IluvatarStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device));
    CHECK_NOTNULL(stream);
    return stream->cuda_stream();
}

unsigned int GridBlocks(int64_t count) { return static_cast<unsigned int>(std::min(count, kMaxBlocks)); }

// All threads participate, including lanes past the last feature. A final
// barrier makes it safe to reuse scratch immediately after this call.
__device__ float BlockSum(float value, float *scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float result = scratch[0];
    __syncthreads();
    return result;
}

__global__ void LayerNormForwardKernel(const float *input, const float *weight, const float *bias, float *output,
                                       float *mean, float *rstd, int64_t rows, int64_t channels, float eps) {
    __shared__ float scratch[kThreads];
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * channels;
        float sum = 0.0F;
        for (int64_t c = threadIdx.x; c < channels; c += kThreads) { sum += input[base + c]; }
        const float row_mean = BlockSum(sum, scratch) / static_cast<float>(channels);

        // Center before squaring: E[x^2] - E[x]^2 loses precision when a row
        // has a large common offset and a small variance.
        float centered_sum = 0.0F;
        for (int64_t c = threadIdx.x; c < channels; c += kThreads) {
            const float centered = input[base + c] - row_mean;
            centered_sum += centered * centered;
        }
        const float variance = BlockSum(centered_sum, scratch) / static_cast<float>(channels);
        const float row_rstd =  common::iluvatar::Rsqrt(variance + eps);
        if (threadIdx.x == 0) {
            mean[row] = row_mean;
            rstd[row] = row_rstd;
        }
        for (int64_t c = threadIdx.x; c < channels; c += kThreads) {
            const float normalized = (input[base + c] - row_mean) * row_rstd;
            output[base + c] = normalized * weight[c] + bias[c];
        }
        __syncthreads();
    }
}

__global__ void LayerNormInputGradKernel(const float *input, const float *weight, const float *mean, const float *rstd,
                                         const float *grad_output, float *grad_input, int64_t rows, int64_t channels) {
    __shared__ float scratch[kThreads];
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * channels;
        const float row_mean = mean[row];
        const float row_rstd = rstd[row];
        float sum_dnorm = 0.0F;
        float sum_dnorm_norm = 0.0F;
        for (int64_t c = threadIdx.x; c < channels; c += kThreads) {
            const float normalized = (input[base + c] - row_mean) * row_rstd;
            const float dnorm = weight[c] * grad_output[base + c];
            sum_dnorm += dnorm;
            sum_dnorm_norm += dnorm * normalized;
        }
        const float mean_dnorm = BlockSum(sum_dnorm, scratch) / static_cast<float>(channels);
        const float mean_dnorm_norm = BlockSum(sum_dnorm_norm, scratch) / static_cast<float>(channels);
        for (int64_t c = threadIdx.x; c < channels; c += kThreads) {
            const float normalized = (input[base + c] - row_mean) * row_rstd;
            const float centered_grad = weight[c] * grad_output[base + c] - mean_dnorm;
            const float projected_grad = common::iluvatar::Fma(-normalized, mean_dnorm_norm, centered_grad);
            grad_input[base + c] = projected_grad * row_rstd;
        }
        __syncthreads();
    }
}

// Each block owns one affine feature, so parameter gradients need no atomics.
__global__ void LayerNormParameterGradKernel(const float *input, const float *mean, const float *rstd,
                                             const float *grad_output, float *grad_weight, float *grad_bias,
                                             int64_t rows, int64_t channels) {
    __shared__ float scratch[kThreads];
    for (int64_t c = blockIdx.x; c < channels; c += gridDim.x) {
        float sum_weight = 0.0F;
        float sum_bias = 0.0F;
        for (int64_t row = threadIdx.x; row < rows; row += kThreads) {
            const int64_t offset = row * channels + c;
            const float upstream = grad_output[offset];
            const float normalized = (input[offset] - mean[row]) * rstd[row];
            sum_weight += upstream * normalized;
            sum_bias += upstream;
        }
        const float weight_result = BlockSum(sum_weight, scratch);
        const float bias_result = BlockSum(sum_bias, scratch);
        if (threadIdx.x == 0) {
            grad_weight[c] = weight_result;
            grad_bias[c] = bias_result;
        }
        __syncthreads();
    }
}

} // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> 
LayerNormForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
                              const std::shared_ptr<Tensor> &bias, float eps) {
    const int64_t rows = CheckInputs(input, weight, bias);
    CHECK(std::isfinite(eps) && eps >= 0.0F) << "Iluvatar LayerNorm eps must be finite and non-negative";
    const auto device = input->GetDevice();
    core::DeviceGuard guard(device);
    const int64_t channels = input->Dims()[2];
    const std::vector<int64_t> stats_dims = {input->Dims()[0], input->Dims()[1]};
    auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
    auto mean = std::make_shared<Tensor>(stats_dims, DataType::kFLOAT32, device);
    auto rstd = std::make_shared<Tensor>(stats_dims, DataType::kFLOAT32, device);
    if (rows != 0) {
        const auto stream = GetIluvatarStream(device);
        LayerNormForwardKernel<<<GridBlocks(rows), kThreads, 0, stream>>>(
            static_cast<const float *>(input->DataPtr()), static_cast<const float *>(weight->DataPtr()),
            static_cast<const float *>(bias->DataPtr()), static_cast<float *>(output->DataPtr()),
            static_cast<float *>(mean->DataPtr()), static_cast<float *>(rstd->DataPtr()), rows, channels, eps);
        ILUVATAR_CUDA_CHECK(cudaGetLastError());
    }
    return {output, mean, rstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> 
LayerNormBackward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
                               const std::shared_ptr<Tensor> &bias, const std::shared_ptr<Tensor> &mean,
                               const std::shared_ptr<Tensor> &rstd, const std::shared_ptr<Tensor> &grad_output) {
    const int64_t rows = CheckInputs(input, weight, bias);
    const auto device = input->GetDevice();
    CheckTensor(mean, device, "mean");
    CheckTensor(rstd, device, "rstd");
    CheckTensor(grad_output, device, "grad_output");
    const std::vector<int64_t> stats_dims = {input->Dims()[0], input->Dims()[1]};
    CHECK(mean->Dims() == stats_dims) << "Iluvatar LayerNorm mean must have shape [B, S]";
    CHECK(rstd->Dims() == stats_dims) << "Iluvatar LayerNorm rstd must have shape [B, S]";
    CHECK(grad_output->Dims() == input->Dims()) << "Iluvatar LayerNorm grad_output shape mismatch";
    core::DeviceGuard guard(device);
    const int64_t channels = input->Dims()[2];
    auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
    auto grad_weight = std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
    auto grad_bias = std::make_shared<Tensor>(bias->Dims(), DataType::kFLOAT32, device);
    if (rows == 0 || weight->Dims()[0] > channels) {
        grad_weight->Fill(0.0F);
    }
    if (rows == 0 || bias->Dims()[0] > channels) {
        grad_bias->Fill(0.0F);
    }
    if (rows == 0) {
        return {grad_input, grad_weight, grad_bias};
    }
    const auto stream = GetIluvatarStream(device);
    LayerNormInputGradKernel<<<GridBlocks(rows), kThreads, 0, stream>>>(
        static_cast<const float *>(input->DataPtr()), static_cast<const float *>(weight->DataPtr()),
        static_cast<const float *>(mean->DataPtr()), static_cast<const float *>(rstd->DataPtr()),
        static_cast<const float *>(grad_output->DataPtr()), static_cast<float *>(grad_input->DataPtr()), rows,
        channels);
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
    LayerNormParameterGradKernel<<<GridBlocks(channels), kThreads, 0, stream>>>(
        static_cast<const float *>(input->DataPtr()), static_cast<const float *>(mean->DataPtr()),
        static_cast<const float *>(rstd->DataPtr()), static_cast<const float *>(grad_output->DataPtr()),
        static_cast<float *>(grad_weight->DataPtr()), static_cast<float *>(grad_bias->DataPtr()), rows, channels);
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
    return {grad_input, grad_weight, grad_bias};
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LayerNormForward, infini_train::kernels::iluvatar::LayerNormForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LayerNormBackward, infini_train::kernels::iluvatar::LayerNormBackward)

} // namespace infini_train::kernels::iluvatar
