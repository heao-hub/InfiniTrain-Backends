#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>

#include <cuda_runtime.h>
#include <glog/logging.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "common/block_reduce.cuh"
#include "common/common_iluvatar.h"
#include "common/kernel_helper.cuh"
#include "runtime/iluvatar_dispatch.h"
#include "runtime/iluvatar_runtime_common.h"

namespace infini_train::kernels::iluvatar {
namespace {

using common::iluvatar::BlockReduce;
using common::iluvatar::Cast;
using common::iluvatar::Exp;
using common::iluvatar::Max;
using common::iluvatar::ToFloat;
constexpr int kThreads = 256;
constexpr int64_t kMaxBlocks = 65535;

// A contiguous [outer, width, inner] tensor has outer * inner independent
// softmax slices. Flatten the grid so a large inner dimension is not limited by grid.y.
struct SoftmaxLayout {
    int64_t slices;
    int64_t width;
    int64_t inner;

    __device__ int64_t Offset(int64_t slice) const {
        // Attention normally reduces the last axis, with no striding.
        return inner == 1 ? slice * width : (slice / inner) * width * inner + slice % inner;
    }
};

void CheckTensor(const std::shared_ptr<Tensor> &tensor) {
    CHECK(tensor) << "Iluvatar Softmax requires a tensor";
    CHECK(tensor->GetDevice().type() == Device::DeviceType::kPrivateUse1);
    CHECK(tensor->IsContiguous()) << "Iluvatar Softmax requires contiguous tensors";
    CHECK(tensor->Dtype() == DataType::kFLOAT32 || tensor->Dtype() == DataType::kBFLOAT16)
        << "Iluvatar Softmax supports FP32 and BF16";
}

SoftmaxLayout GetLayout(const Tensor &tensor, int64_t dim) {
    const auto &dims = tensor.Dims();
    const auto rank = static_cast<int64_t>(dims.size());
    CHECK(dim >= -rank && dim < rank) << "Iluvatar Softmax: invalid dim " << dim << " for rank " << rank;
    if (dim < 0) {
        dim += rank;
    }

    // Check the shape against the allocated storage before forming device offsets.
    int64_t elements = 1;
    for (const auto extent : dims) {
        CHECK_GE(extent, 0);
        if (extent != 0) {
            CHECK_LE(elements, std::numeric_limits<int64_t>::max() / extent);
        }
        elements *= extent;
    }
    CHECK_EQ(static_cast<size_t>(elements), tensor.NumElements());
    if (elements == 0) {
        return {};
    }
    int64_t inner = 1;
    for (int64_t i = dim + 1; i < rank; ++i) { 
        inner *= dims[i]; 
    }
    return {elements / dims[dim], dims[dim], inner};
}

cudaStream_t GetIluvatarStream(Device device) {
    auto *stream
        = dynamic_cast<core::iluvatar::IluvatarStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device));
    CHECK_NOTNULL(stream);
    return stream->cuda_stream();
}

template <typename T> 
__global__ void SoftmaxForwardKernel(const T *input, T *output, SoftmaxLayout layout) {
    __shared__ float scratch[kThreads];
    for (int64_t slice = blockIdx.x; slice < layout.slices; slice += gridDim.x) {
        const int64_t base = layout.Offset(slice);
        float local_max = -INFINITY;
        for (int64_t j = threadIdx.x; j < layout.width; j += kThreads) {
            local_max = Max(local_max, ToFloat(input[base + j * layout.inner]));
        }
        const float maximum = BlockReduce<true>(local_max, scratch);

        // Keep one exponential per lane in FP32. Only longer slices need to
        // recompute the tail, and BF16 rounds just once, after normalization.
        float first = 0.0F;
        float sum = 0.0F;
        for (int64_t j = threadIdx.x; j < layout.width; j += kThreads) {
            const float value = Exp(ToFloat(input[base + j * layout.inner]) - maximum);
            if (j < kThreads) {
                first = value;
            }
            sum += value;
        }
        const float denominator = BlockReduce<false>(sum, scratch);
        for (int64_t j = threadIdx.x; j < layout.width; j += kThreads) {
            const int64_t idx = base + j * layout.inner;
            const float value = j < kThreads ? first : Exp(ToFloat(input[idx]) - maximum);
            output[idx] = Cast<T>(value / denominator);
        }
    }
}

template <typename G, typename T, typename R>
__global__ void SoftmaxBackwardKernel(const G *grad_output, const T *output, R *grad_input, SoftmaxLayout layout) {
    __shared__ float scratch[kThreads];
    for (int64_t slice = blockIdx.x; slice < layout.slices; slice += gridDim.x) {
        const int64_t base = layout.Offset(slice);
        float sum = 0.0F;
        for (int64_t j = threadIdx.x; j < layout.width; j += kThreads) {
            const int64_t idx = base + j * layout.inner;
            sum += ToFloat(grad_output[idx]) * ToFloat(output[idx]);
        }
        const float dot = BlockReduce<false>(sum, scratch);
        for (int64_t j = threadIdx.x; j < layout.width; j += kThreads) {
            const int64_t idx = base + j * layout.inner;
            grad_input[idx] = Cast<R>(ToFloat(output[idx]) * (ToFloat(grad_output[idx]) - dot));
        }
    }
}

} // namespace

std::shared_ptr<Tensor> SoftmaxForward(const std::shared_ptr<Tensor> &input, int64_t dim) {
    CheckTensor(input);
    const auto layout = GetLayout(*input, dim);
    const auto device = input->GetDevice();
    core::DeviceGuard guard(device);
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
    if (layout.slices == 0) {
        return output;
    }

    const auto stream = GetIluvatarStream(device);
    const auto blocks = static_cast<unsigned int>(std::min(layout.slices, kMaxBlocks));
    core::iluvatar::DispatchIluvatarFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        input->Dtype(),
        [=]<typename T>() {
            SoftmaxForwardKernel<<<blocks, kThreads, 0, stream>>>(static_cast<const T *>(input->DataPtr()),
                                                                  static_cast<T *>(output->DataPtr()), layout);
        },
        "Iluvatar SoftmaxForward");
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
    return output;
}

std::shared_ptr<Tensor> SoftmaxBackward(const std::shared_ptr<Tensor> &grad_output,
                                        const std::shared_ptr<Tensor> &output, int64_t dim) {
    CheckTensor(output);
    CheckTensor(grad_output);
    const auto device = output->GetDevice();
    CHECK(grad_output->GetDevice() == device) << "Iluvatar SoftmaxBackward: device mismatch";
    CHECK(grad_output->Dims() == output->Dims()) << "Iluvatar SoftmaxBackward: shape mismatch";
    const auto layout = GetLayout(*output, dim);
    core::DeviceGuard guard(device);
    const auto dtype = PromoteDataTypes(grad_output->Dtype(), output->Dtype());
    auto grad_input = std::make_shared<Tensor>(output->Dims(), dtype, device);
    if (layout.slices == 0) {
        return grad_input;
    }

    const auto stream = GetIluvatarStream(device);
    const auto blocks = static_cast<unsigned int>(std::min(layout.slices, kMaxBlocks));
    using Types = DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>;
    core::iluvatar::DispatchIluvatarFunc<Types, Types>(
        {grad_output->Dtype(), output->Dtype()},
        [=]<typename G, typename T>() {
            // FP32/BF16 mixed pairs promote to FP32 without temporary casts.
            using R = std::conditional_t<std::is_same_v<G, T>, T, float>;
            SoftmaxBackwardKernel<<<blocks, kThreads, 0, stream>>>(static_cast<const G *>(grad_output->DataPtr()),
                                                                   static_cast<const T *>(output->DataPtr()),
                                                                   static_cast<R *>(grad_input->DataPtr()), layout);
        },
        "Iluvatar SoftmaxBackward");
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
    return grad_input;
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SoftmaxForward, infini_train::kernels::iluvatar::SoftmaxForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SoftmaxBackward, infini_train::kernels::iluvatar::SoftmaxBackward)

} // namespace infini_train::kernels::iluvatar
