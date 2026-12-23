#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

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
using common::iluvatar::Log;
using common::iluvatar::Max;
using common::iluvatar::ToFloat;
using LogitTypes = DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>;
using TargetTypes = DataTypeList<DataType::kUINT8, DataType::kINT64>;

constexpr int kThreads = 256;
constexpr int64_t kMaxBlocks = 65535;

struct Layout {
    int64_t rows;
    int64_t classes;

    unsigned int Blocks() const { 
        return static_cast<unsigned int>(std::min(rows, kMaxBlocks));
    }
};

Layout CheckInputs(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target) {
    CHECK(input && target);
    CHECK(input->GetDevice().type() == Device::DeviceType::kPrivateUse1);
    CHECK(input->GetDevice() == target->GetDevice()) << "CrossEntropy: target device mismatch";
    CHECK(input->IsContiguous() && target->IsContiguous()) << "CrossEntropy requires contiguous tensors";
    CHECK(input->Dtype() == DataType::kFLOAT32 || input->Dtype() == DataType::kBFLOAT16)
        << "CrossEntropy expects FP32 or BF16 logits";
    CHECK(target->Dtype() == DataType::kUINT8 || target->Dtype() == DataType::kINT64)
        << "CrossEntropy expects UINT8 or INT64 class indices";

    const auto &dims = input->Dims();
    CHECK_GE(dims.size(), 2U) << "CrossEntropy expects logits shaped [..., classes]";
    int64_t elements = 1;
    for (const int64_t extent : dims) {
        CHECK_GT(extent, 0) << "CrossEntropy requires nonempty samples and classes";
        CHECK_LE(elements, std::numeric_limits<int64_t>::max() / extent);
        elements *= extent;
    }
    CHECK_EQ(static_cast<size_t>(elements), input->NumElements());
    const int64_t rows = elements / dims.back();
    CHECK_EQ(static_cast<size_t>(rows), target->NumElements()) << "CrossEntropy expects one label per sample";
    return {rows, dims.back()};
}

cudaStream_t GetIluvatarStream(Device device) {
    auto *stream
        = dynamic_cast<core::iluvatar::IluvatarStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device));
    CHECK_NOTNULL(stream);
    return stream->cuda_stream();
}

// Avoid a device-side nanf symbol dependency on CoreX 1.2.
__device__ float QuietNaN() { return __int_as_float(0x7fc00000); }

struct RowStats {
    float maximum;
    float sum_exp;
};

template <typename T> __device__ RowStats ComputeRowStats(const T *row, int64_t classes, float (&scratch)[kThreads]) {
    float local_max = -INFINITY;
    for (int64_t c = threadIdx.x; c < classes; c += kThreads) { 
        local_max = Max(local_max, ToFloat(row[c])); 
    }
    const float maximum = BlockReduce<true>(local_max, scratch);
    float sum = 0.0F;
    for (int64_t c = threadIdx.x; c < classes; c += kThreads) { 
        sum += Exp(ToFloat(row[c]) - maximum); 
    }
    return {maximum, BlockReduce<false>(sum, scratch)};
}

// Each block owns whole rows. Only one FP32 partial per block is needed.
template <typename T, typename Label>
__global__ void CrossEntropyForwardKernel(const T *input, const Label *target, float *partials, Layout layout) {
    __shared__ float scratch[kThreads];
    float partial = 0.0F;
    for (int64_t r = blockIdx.x; r < layout.rows; r += gridDim.x) {
        const T *row = input + r * layout.classes;
        const auto stats = ComputeRowStats(row, layout.classes, scratch);
        if (threadIdx.x == 0) {
            // Validate the full INT64 index before loading the target logit.
            const int64_t label = target[r];
            if (label < 0 || label >= layout.classes) {
                partial = QuietNaN();
            } else {
                // Subtract first so a large common offset cannot absorb log(sum_exp).
                const float shifted_target = ToFloat(row[label]) - stats.maximum;
                const float loss = Log(stats.sum_exp) - shifted_target;
                partial += loss / static_cast<float>(layout.rows);
            }
        }
    }
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = partial;
    }
}

template <typename T> __global__ void FinalizeLossKernel(const float *partials, T *output, unsigned int count) {
    __shared__ float scratch[kThreads];
    float sum = 0.0F;
    for (unsigned int i = threadIdx.x; i < count; i += kThreads) { 
        sum += partials[i]; 
    }
    const float mean = BlockReduce<false>(sum, scratch);
    if (threadIdx.x == 0) {
        output[0] = Cast<T>(mean);
    }
}

// Autograd saves logits and labels. Recompute the normalizer in FP32 to avoid
// saving a second [rows, classes] tensor of probabilities.
template <typename T, typename Label>
__global__ void CrossEntropyBackwardKernel(const T *input, const Label *target, const T *grad_output, T *grad_input,
                                           Layout layout) {
    __shared__ float scratch[kThreads];
    const float scale = ToFloat(grad_output[0]) / static_cast<float>(layout.rows);
    for (int64_t r = blockIdx.x; r < layout.rows; r += gridDim.x) {
        const int64_t label = target[r];
        T *dx = grad_input + r * layout.classes;
        if (label < 0 || label >= layout.classes) {
            for (int64_t c = threadIdx.x; c < layout.classes; c += kThreads) { 
                dx[c] = Cast<T>(QuietNaN()); 
            }
            continue;
        }
        const T *row = input + r * layout.classes;
        const auto stats = ComputeRowStats(row, layout.classes, scratch);
        for (int64_t c = threadIdx.x; c < layout.classes; c += kThreads) {
            const float p = Exp(ToFloat(row[c]) - stats.maximum) / stats.sum_exp;
            dx[c] = Cast<T>((p - (c == label ? 1.0F : 0.0F)) * scale);
        }
    }
}

} // namespace

std::shared_ptr<Tensor> CrossEntropyForward(const std::shared_ptr<Tensor> &input,
                                            const std::shared_ptr<Tensor> &target) {
    const auto layout = CheckInputs(input, target);
    const auto device = input->GetDevice();
    core::DeviceGuard guard(device);
    const auto stream = GetIluvatarStream(device);
    const auto blocks = layout.Blocks();
    auto partials = std::make_shared<Tensor>(std::vector<int64_t>{blocks}, DataType::kFLOAT32, device);
    auto output = std::make_shared<Tensor>(std::vector<int64_t>{}, input->Dtype(), device);
    core::iluvatar::DispatchIluvatarFunc<LogitTypes, TargetTypes>(
        {input->Dtype(), target->Dtype()},
        [=]<typename T, typename Label>() {
            auto *sums = static_cast<float *>(partials->DataPtr());
            CrossEntropyForwardKernel<<<blocks, kThreads, 0, stream>>>(
                static_cast<const T *>(input->DataPtr()), static_cast<const Label *>(target->DataPtr()), sums, layout);
            ILUVATAR_CUDA_CHECK(cudaGetLastError());
            FinalizeLossKernel<<<1, kThreads, 0, stream>>>(sums, static_cast<T *>(output->DataPtr()), blocks);
            ILUVATAR_CUDA_CHECK(cudaGetLastError());
        },
        "Iluvatar CrossEntropyForward");
    return output;
}

std::shared_ptr<Tensor> CrossEntropyBackward(const std::shared_ptr<Tensor> &input,
                                             const std::shared_ptr<Tensor> &target,
                                             const std::shared_ptr<Tensor> &grad_output) {
    const auto layout = CheckInputs(input, target);
    const auto device = input->GetDevice();
    CHECK(grad_output && grad_output->Dims().empty()) << "CrossEntropyBackward expects a scalar loss gradient";
    CHECK(grad_output->GetDevice() == device && grad_output->IsContiguous());
    CHECK(grad_output->Dtype() == input->Dtype()) << "CrossEntropyBackward expects matching loss and gradient dtypes";
    core::DeviceGuard guard(device);
    const auto stream = GetIluvatarStream(device);
    const auto blocks = layout.Blocks();
    auto grad_input = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
    core::iluvatar::DispatchIluvatarFunc<LogitTypes, TargetTypes>(
        {input->Dtype(), target->Dtype()},
        [=]<typename T, typename Label>() {
            CrossEntropyBackwardKernel<<<blocks, kThreads, 0, stream>>>(
                static_cast<const T *>(input->DataPtr()), static_cast<const Label *>(target->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()), static_cast<T *>(grad_input->DataPtr()), layout);
            ILUVATAR_CUDA_CHECK(cudaGetLastError());
        },
        "Iluvatar CrossEntropyBackward");
    return grad_input;
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, CrossEntropyForward,
                infini_train::kernels::iluvatar::CrossEntropyForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, CrossEntropyBackward,
                infini_train::kernels::iluvatar::CrossEntropyBackward)

} // namespace infini_train::kernels::iluvatar
