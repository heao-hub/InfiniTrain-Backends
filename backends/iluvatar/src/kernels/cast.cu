#include <algorithm>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/common.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "common/kernel_helper.cuh"
#include "runtime/iluvatar_dispatch.h"
#include "runtime/iluvatar_runtime_common.h"

namespace infini_train::kernels::iluvatar {

template <typename Tdst, typename Tsrc>
__global__ void CastKernel(Tdst *dst, const Tsrc *src, size_t num_elements, size_t offset) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x + offset;
    if (idx < num_elements) {
        dst[idx] = common::iluvatar::Cast<Tdst>(src[idx]);
    }
}

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
    auto dst_tensor = std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
    auto device = input->GetDevice();
    const auto cuda_stream = dynamic_cast<infini_train::core::iluvatar::IluvatarStream *>(
                                 infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
                                 ->cuda_stream();

    const size_t num_elements = input->NumElements();
    constexpr unsigned int threads_per_block = 256;
    // grid.x is limited to 2^31 - 1 blocks, so larger tensors are cast in passes.
    constexpr int64_t max_blocks_per_grid = (1LL << 31) - 1;
    const int64_t total_blocks = static_cast<int64_t>((num_elements + threads_per_block - 1) / threads_per_block);
    const dim3 block_dims(threads_per_block);
    const dim3 grid_dims(static_cast<unsigned int>(std::min(total_blocks, max_blocks_per_grid)));
    const size_t step = static_cast<size_t>(grid_dims.x) * block_dims.x;

    core::iluvatar::DispatchIluvatarFunc<DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>,
                                         DataTypeList<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>>(
        {dtype, input->Dtype()},
        [=]<typename Tdst, typename Tsrc>() {
            auto dst = static_cast<Tdst *>(dst_tensor->DataPtr());
            auto src = static_cast<const Tsrc *>(input->DataPtr());

            for (size_t offset = 0; offset < num_elements; offset += step) {
                CastKernel<<<grid_dims, block_dims, 0, cuda_stream>>>(dst, src, num_elements, offset);
            }
        },
        "Iluvatar Cast");

    return {dst_tensor};
}

} // namespace infini_train::kernels::iluvatar

namespace infini_train::kernels::iluvatar {

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, Cast, infini_train::kernels::iluvatar::Cast)

} // namespace infini_train::kernels::iluvatar
