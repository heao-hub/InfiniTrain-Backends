#include <cstddef>
#include <memory>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "common/common_iluvatar.h"
#include "common/kernel_helper.cuh"
#include "runtime/iluvatar_dispatch.h"
#include "runtime/iluvatar_runtime_common.h"

namespace infini_train::kernels::iluvatar {
namespace {

namespace math = common::iluvatar;
constexpr int kThreads = 256;

cudaStream_t GetIluvatarStream(Device device) {
    auto *stream = dynamic_cast<core::iluvatar::IluvatarStream *>(
        core::GetDeviceGuardImpl(device.type())->GetStream(device));
    CHECK_NOTNULL(stream);
    return stream->cuda_stream();
}

void CheckFp32(DataType dtype, const char *context) {
    CHECK_EQ(dtype, DataType::kFLOAT32) << context << " currently supports only float32, got "
                                       << kDataTypeToDesc.at(dtype);
}

template <typename T>
__global__ void SigmoidForwardKernel(T *output, const T *input, size_t num_elements) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        output[index] = math::Sigmoid(input[index]);
    }
}

template <typename T>
__global__ void SigmoidBackwardKernel(T *grad_input, const T *output, const T *grad_output, size_t num_elements) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        const float sigmoid = math::ToFloat(output[index]);
        const float upstream = math::ToFloat(grad_output[index]);
        grad_input[index] = math::Cast<T>(math::Mul(math::Mul(upstream, sigmoid), math::Sub(1.0F, sigmoid)));
    }
}

template <typename T>
void LaunchSigmoidForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &output,
                          cudaStream_t stream) {
    const size_t num_elements = input->NumElements();
    const dim3 block(kThreads);
    const dim3 grid(static_cast<unsigned int>((num_elements + kThreads - 1) / kThreads));
    SigmoidForwardKernel<T><<<grid, block, 0, stream>>>(static_cast<T *>(output->DataPtr()),
                                                        static_cast<const T *>(input->DataPtr()), num_elements);
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void LaunchSigmoidBackward(const std::shared_ptr<Tensor> &output, const std::shared_ptr<Tensor> &grad_output,
                           const std::shared_ptr<Tensor> &grad_input, cudaStream_t stream) {
    const size_t num_elements = output->NumElements();
    const dim3 block(kThreads);
    const dim3 grid(static_cast<unsigned int>((num_elements + kThreads - 1) / kThreads));
    SigmoidBackwardKernel<T><<<grid, block, 0, stream>>>(static_cast<T *>(grad_input->DataPtr()),
                                                         static_cast<const T *>(output->DataPtr()),
                                                         static_cast<const T *>(grad_output->DataPtr()), num_elements);
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
}

template <typename T>
__global__ void AccumulateGradKernel(const T *gradient, float rate, T *tensor, size_t num_elements) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        const float update = math::Mul(rate, math::ToFloat(gradient[index]));
        tensor[index] = math::Cast<T>(math::Add(math::ToFloat(tensor[index]), update));
    }
}

template <typename T>
void LaunchAccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate, const std::shared_ptr<Tensor> &tensor,
                          cudaStream_t stream) {
    const size_t num_elements = gradient->NumElements();
    const dim3 block(kThreads);
    const dim3 grid(static_cast<unsigned int>((num_elements + kThreads - 1) / kThreads));
    AccumulateGradKernel<T><<<grid, block, 0, stream>>>(static_cast<const T *>(gradient->DataPtr()), rate,
                                                         static_cast<T *>(tensor->DataPtr()), num_elements);
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::shared_ptr<Tensor> SigmoidForward(const std::shared_ptr<Tensor> &input) {
    CHECK(input);
    CheckFp32(input->Dtype(), "Iluvatar SigmoidForward");
    CHECK(input->IsContiguous()) << "Iluvatar SigmoidForward requires contiguous input";
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());
    if (input->NumElements() == 0) {
        return output;
    }
    const auto stream = GetIluvatarStream(input->GetDevice());
    core::iluvatar::DispatchIluvatarFunc<DataType::kFLOAT32>(
        input->Dtype(),
        [=]<typename T>() { LaunchSigmoidForward<T>(input, output, stream); },
        "Iluvatar SigmoidForward");
    return output;
}

std::shared_ptr<Tensor> SigmoidBackward(const std::shared_ptr<Tensor> &output,
                                        const std::shared_ptr<Tensor> &grad_output) {
    CHECK(output && grad_output);
    CHECK(output->GetDevice() == grad_output->GetDevice());
    CHECK(output->Dtype() == grad_output->Dtype()) << "Iluvatar SigmoidBackward requires matching dtypes";
    CHECK(output->Dims() == grad_output->Dims()) << "Iluvatar SigmoidBackward requires matching shapes";
    CHECK(output->IsContiguous() && grad_output->IsContiguous())
        << "Iluvatar SigmoidBackward requires contiguous tensors";
    CheckFp32(output->Dtype(), "Iluvatar SigmoidBackward");
    auto grad_input = std::make_shared<Tensor>(output->Dims(), output->Dtype(), output->GetDevice());
    if (output->NumElements() == 0) {
        return grad_input;
    }
    const auto stream = GetIluvatarStream(output->GetDevice());
    core::iluvatar::DispatchIluvatarFunc<DataType::kFLOAT32>(
        output->Dtype(),
        [=]<typename T>() { LaunchSigmoidBackward<T>(output, grad_output, grad_input, stream); },
        "Iluvatar SigmoidBackward");
    return grad_input;
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate, const std::shared_ptr<Tensor> &tensor) {
    CHECK(gradient && tensor);
    CHECK(gradient->Dtype() == tensor->Dtype()) << "Iluvatar AccumulateGrad requires matching dtypes";
    CHECK(gradient->Dims() == tensor->Dims()) << "Iluvatar AccumulateGrad requires matching shapes";
    CHECK(gradient->GetDevice() == tensor->GetDevice());
    CHECK(gradient->IsContiguous() && tensor->IsContiguous());
    CheckFp32(gradient->Dtype(), "Iluvatar AccumulateGrad");
    if (gradient->NumElements() == 0) {
        return;
    }
    const auto stream = GetIluvatarStream(tensor->GetDevice());
    core::iluvatar::DispatchIluvatarFunc<DataType::kFLOAT32>(
        gradient->Dtype(),
        [=]<typename T>() { LaunchAccumulateGrad<T>(gradient, rate, tensor, stream); },
        "Iluvatar AccumulateGrad");
}

} // namespace infini_train::kernels::iluvatar

namespace infini_train::kernels::iluvatar {

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SigmoidForward, infini_train::kernels::iluvatar::SigmoidForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SigmoidBackward, infini_train::kernels::iluvatar::SigmoidBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, AccumulateGrad, infini_train::kernels::iluvatar::AccumulateGrad)

} // namespace infini_train::kernels::iluvatar
