#include <cstdint>
#include <memory>
#include <type_traits>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "common/kernel_helper.cuh"
#include "runtime/iluvatar_dispatch.h"
#include "runtime/iluvatar_runtime_common.h"

namespace infini_train::kernels::iluvatar {

template <typename T> __global__ void FillKernel(T *data, T value, size_t size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        data[idx] = value;
    }
}

void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
    const int64_t num_tokens = tensor->NumElements();
    if (num_tokens == 0) {
        return;
    }

    constexpr unsigned int threads_per_block = 256;
    const dim3 block_dims(threads_per_block);
    const dim3 grid_dims(static_cast<unsigned int>((num_tokens + threads_per_block - 1) / threads_per_block));
    auto device = tensor->GetDevice();
    const auto cuda_stream = dynamic_cast<infini_train::core::iluvatar::IluvatarStream *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
                                 ->cuda_stream();

    core::iluvatar::DispatchIluvatarFunc<INFINI_ALL_NUMERIC_TYPES>(
        tensor->Dtype(),
        [=]<typename T>() {
            T casted_value;
            if constexpr (std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16>) {
                // Scalar::to<T>() would otherwise static_cast straight to a backend-native type.
                casted_value = common::iluvatar::Cast<T>(scalar.to<float>());
            } else {
                casted_value = scalar.to<T>();
            }
            FillKernel<T><<<grid_dims, block_dims, 0, cuda_stream>>>(static_cast<T *>(tensor->DataPtr()), casted_value,
                                                                     tensor->NumElements());
        },
        "Iluvatar Fill");
}

} // namespace infini_train::kernels::iluvatar

namespace infini_train::kernels::iluvatar {

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, Fill, infini_train::kernels::iluvatar::Fill)

} // namespace infini_train::kernels::iluvatar
