#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <glog/logging.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "common/broadcast.cuh"
#include "common/common_iluvatar.h"
#include "common/kernel_helper.cuh"
#include "runtime/iluvatar_dispatch.h"
#include "runtime/iluvatar_runtime_common.h"

namespace infini_train::kernels::iluvatar {
namespace {

using common::iluvatar::BroadcastIndex;
using common::iluvatar::Cast;
using common::iluvatar::CheckedNumel;
using common::iluvatar::MakeBroadcastPlan;
using common::iluvatar::ToFloat;
using core::iluvatar::DispatchIluvatarFunc;

constexpr auto kDevice = Device::DeviceType::kPrivateUse1;
constexpr int kThreads = 256;
constexpr int kMaxBlocks = 65535;

void CheckTensor(const std::shared_ptr<Tensor> &tensor) {
    CHECK(tensor && tensor->GetDevice().type() == kDevice);
    CHECK(tensor->IsContiguous());
    CHECK_EQ(tensor->NumElements(), static_cast<size_t>(CheckedNumel(tensor->Dims())));
}

void CheckFloatTensor(const std::shared_ptr<Tensor> &tensor) {
    CheckTensor(tensor);
    CHECK(tensor->Dtype() == DataType::kFLOAT32 || tensor->Dtype() == DataType::kBFLOAT16)
        << "Expected FP32 or BF16 for the Iluvatar transform";
}

void CheckCompatible(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other) {
    CheckTensor(other);
    CHECK(input->GetDevice() == other->GetDevice()) << "Transform device mismatch";
    CHECK(input->Dtype() == other->Dtype()) << "Transform dtype mismatch";
}

std::shared_ptr<Tensor> Allocate(const std::shared_ptr<Tensor> &like, const std::vector<int64_t> &dims) {
    CheckedNumel(dims);
    return std::make_shared<Tensor>(dims, like->Dtype(), like->GetDevice());
}

size_t Axis(int64_t dim, int64_t rank) {
    if (dim < 0) {
        dim += rank;
    }
    CHECK_GE(dim, 0);
    CHECK_LT(dim, rank);
    return static_cast<size_t>(dim);
}

cudaStream_t GetIluvatarStream(Device device) {
    auto *stream
        = dynamic_cast<core::iluvatar::IluvatarStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device));
    CHECK_NOTNULL(stream);
    return stream->cuda_stream();
}

unsigned int Blocks(int64_t count) {
    return static_cast<unsigned int>(std::min<int64_t>((count + kThreads - 1) / kThreads, kMaxBlocks));
}

// Only called for nonempty tensors whose total element count fits in int.
int InnerSize(const std::vector<int64_t> &dims, size_t axis) {
    int inner = 1;
    for (size_t i = axis + 1; i < dims.size(); ++i) {
        inner *= dims[i];
    }
    return inner;
}

// Map a contiguous element index to a location in a larger or permuted tensor.
// Unit axes consume no coordinate. The framework's int element limit therefore
// bounds the number of stored axes even for very high rank inputs.
struct TransformIndex {
    struct Dimension {
        int extent;
        int stride;
    };
    Dimension axes[std::numeric_limits<int>::digits];
    int rank;
    int offset;

    // Append from innermost to outermost. Flatten adjacent contiguous runs.
    void Append(int extent, int stride) {
        if (extent <= 1) {
            return;
        }
        if (rank && static_cast<int64_t>(axes[rank - 1].stride) * axes[rank - 1].extent == stride) {
            axes[rank - 1].extent *= extent;
        } else {
            axes[rank++] = {extent, stride};
        }
    }

    __device__ int Map(int i) const {
        if (rank == 0) {
            return offset;
        }
        int result = offset;
        for (int d = 0; d < rank - 1; ++d) {
            result += (i % axes[d].extent) * axes[d].stride;
            i /= axes[d].extent;
        }
        return result + i * axes[rank - 1].stride;
    }
};

template <typename T>
__global__ void CopyRegionKernel(const T *src, T *dst, TransformIndex index, int count, bool scatter) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const int mapped = index.Map(static_cast<int>(i));
        if (scatter) {
            dst[mapped] = src[i];
        } else {
            dst[i] = src[mapped];
        }
    }
}

// Scatter is used only for injective maps. All metadata travels by value on
// the launch, so there are no temporary device strides or stream barriers.
void CopyRegion(const std::shared_ptr<Tensor> &src, const std::shared_ptr<Tensor> &dst, TransformIndex index,
                bool scatter) {
    const int count = scatter ? src->NumElements() : dst->NumElements();
    if (!count) {
        return;
    }
    const auto blocks = Blocks(count);
    const auto stream = GetIluvatarStream(src->GetDevice());
    DispatchIluvatarFunc<INFINI_ALL_NUMERIC_TYPES, DataType::kBOOL>(
        src->Dtype(),
        [=]<typename T>() {
            CopyRegionKernel<<<blocks, kThreads, 0, stream>>>(static_cast<const T *>(src->DataPtr()),
                                                             static_cast<T *>(dst->DataPtr()), index, count, scatter);
        },
        "Iluvatar transform copy");
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
}

std::shared_ptr<Tensor> TransposeImpl(const std::shared_ptr<Tensor> &input, int64_t dim0, int64_t dim1) {
    CheckTensor(input);
    auto dims = input->Dims();
    const size_t a = Axis(dim0, dims.size());
    const size_t b = Axis(dim1, dims.size());
    std::swap(dims[a], dims[b]);
    auto output = Allocate(input, dims);
    if (!output->NumElements()) {
        return output;
    }

    std::vector<int> strides(dims.size(), 1);
    for (size_t i = dims.size() - 1; i > 0; --i) {
        strides[i - 1] = strides[i] * input->Dims()[i];
    }
    std::swap(strides[a], strides[b]);
    TransformIndex index{};
    for (size_t i = dims.size(); i-- > 0;) {
        index.Append(dims[i], strides[i]);
    }
    CopyRegion(input, output, index, false);
    return output;
}

struct SlicePlan {
    std::vector<int64_t> dims;
    TransformIndex index{};
};

SlicePlan MakeSlicePlan(const std::vector<int64_t> &dims, const std::vector<int64_t> &starts,
                        const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
    CHECK_EQ(starts.size(), dims.size());
    CHECK_EQ(ends.size(), dims.size());
    CHECK_EQ(steps.size(), dims.size());
    SlicePlan plan;
    for (size_t i = 0; i < dims.size(); ++i) {
        CHECK_GE(starts[i], 0);
        CHECK_LE(starts[i], ends[i]);
        CHECK_LE(ends[i], dims[i]);
        CHECK_GT(steps[i], 0);
        const int64_t span = ends[i] - starts[i];
        plan.dims.push_back(span == 0 ? 0 : 1 + (span - 1) / steps[i]);
    }
    if (!CheckedNumel(plan.dims)) {
        return plan;
    }
    int stride = 1;
    for (size_t i = dims.size(); i-- > 0;) {
        plan.index.offset += starts[i] * stride;
        // A singleton may have a step even larger than the entire tensor.
        if (plan.dims[i] > 1) {
            plan.index.Append(plan.dims[i], stride * steps[i]);
        }
        stride *= dims[i];
    }
    return plan;
}

// Concat joins consecutive intervals on one axis. Stack joins intervals of
// width one on a newly inserted axis. Splitting reverses the same copy.
struct Partition {
    std::vector<int64_t> dims;
    size_t axis;
    bool stack;

    int64_t Width(const std::vector<int64_t> &part) const { return stack ? 1 : part[axis]; }

    void Transfer(const std::shared_ptr<Tensor> &whole, const std::shared_ptr<Tensor> &part, int64_t start,
                  bool join) const {
        if (!part->NumElements()) {
            return;
        }
        const int inner = InnerSize(dims, axis);
        const int row = dims[axis] * inner;
        TransformIndex index{};
        index.offset = start * inner;
        index.Append(Width(part->Dims()) * inner, 1);
        index.Append(whole->NumElements() / row, row);
        if (join) {
            CopyRegion(part, whole, index, true);
        } else {
            CopyRegion(whole, part, index, false);
        }
    }
};

Partition MakePartition(const std::vector<std::vector<int64_t>> &parts, int64_t dim, bool stack) {
    CHECK(!parts.empty());
    const auto &first = parts.front();
    const size_t axis = Axis(dim, first.size() + (stack ? 1 : 0));
    Partition plan{first, axis, stack};
    if (stack) {
        plan.dims.insert(plan.dims.begin() + axis, 0);
    }
    plan.dims[axis] = 0;
    for (const auto &part : parts) {
        CheckedNumel(part);
        CHECK_EQ(part.size(), first.size());
        for (size_t i = 0; i < part.size(); ++i) {
            if (stack || i != axis) {
                CHECK_EQ(part[i], first[i]);
            }
        }
        CHECK_LE(plan.Width(part), std::numeric_limits<int>::max() - plan.dims[axis]);
        plan.dims[axis] += plan.Width(part);
    }
    CheckedNumel(plan.dims);
    return plan;
}

std::shared_ptr<Tensor> Join(const std::vector<std::shared_ptr<Tensor>> &parts, int64_t dim, bool stack) {
    CHECK(!parts.empty());
    CheckTensor(parts.front());
    std::vector<std::vector<int64_t>> shapes;
    for (const auto &part : parts) {
        CheckCompatible(parts.front(), part);
        shapes.push_back(part->Dims());
    }
    const auto plan = MakePartition(shapes, dim, stack);
    auto output = Allocate(parts.front(), plan.dims);
    int64_t start = 0;
    for (const auto &part : parts) {
        plan.Transfer(output, part, start, true);
        start += plan.Width(part->Dims());
    }
    return output;
}

std::vector<std::shared_ptr<Tensor>> Separate(const std::shared_ptr<Tensor> &whole,
                                              const std::vector<std::vector<int64_t>> &shapes, int64_t dim,
                                              bool stack) {
    const auto plan = MakePartition(shapes, dim, stack);
    CHECK(whole->Dims() == plan.dims);
    std::vector<std::shared_ptr<Tensor>> parts;
    int64_t start = 0;
    for (const auto &shape : shapes) {
        auto part = Allocate(whole, shape);
        plan.Transfer(whole, part, start, false);
        start += plan.Width(shape);
        parts.push_back(std::move(part));
    }
    return parts;
}

std::vector<std::vector<int64_t>> SplitShapes(const std::vector<int64_t> &dims, int64_t split_size, int dim) {
    CHECK_GT(split_size, 0);
    const auto axis = Axis(dim, dims.size());
    std::vector<std::vector<int64_t>> shapes;
    for (int64_t left = dims[axis]; left > 0; left -= split_size) {
        shapes.push_back(dims);
        shapes.back()[axis] = std::min(split_size, left);
    }
    return shapes;
}

template <typename T>
__global__ void RepeatGradKernel(const T *dy, T *dx, int count, int inner, int repeat) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const int base = (i / inner) * repeat * inner + i % inner;
        float sum = 0.0f;
        for (int r = 0; r < repeat; ++r) {
            sum += ToFloat(dy[base + r * inner]);
        }
        dx[i] = Cast<T>(sum);
    }
}

template <typename T>
__global__ void TriangleKernel(const T *input, T *output, int count, int rows, int cols, int64_t diagonal, bool upper) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const int64_t delta = i % cols - (i / cols) % rows;
        const bool keep = upper ? delta >= diagonal : delta <= diagonal;
        output[i] = keep ? input[i] : Cast<T>(0.0f);
    }
}

// Applying the same diagonal predicate to the upstream gradient is the adjoint.
template <bool Upper>
std::shared_ptr<Tensor> Triangle(const std::shared_ptr<Tensor> &input, int64_t diagonal) {
    CheckFloatTensor(input);
    const auto &dims = input->Dims();
    CHECK_GE(dims.size(), 2U);
    auto output = Allocate(input, dims);
    const int count = output->NumElements();
    if (!count) {
        return output;
    }
    const int rows = dims[dims.size() - 2];
    const int cols = dims.back();
    const auto blocks = Blocks(count);
    const auto stream = GetIluvatarStream(input->GetDevice());
    DispatchIluvatarFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        input->Dtype(),
        [=]<typename T>() {
            TriangleKernel<<<blocks, kThreads, 0, stream>>>(static_cast<const T *>(input->DataPtr()),
                                                           static_cast<T *>(output->DataPtr()), count, rows, cols,
                                                           diagonal, Upper);
        },
        "Iluvatar triangular mask");
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
    return output;
}

template <typename T, typename M>
__global__ void MaskKernel(const T *input, const M *mask, T *output, int count, BroadcastIndex index, float value) {
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int src, m;
        index.Inputs(static_cast<int>(i), src, m);
        // c90338c represents comparisons as numeric 0/1 masks.
        const float diff = ToFloat(mask[m]) - 1.0f;
        output[i] = (diff > -1e-5f && diff < 1e-5f) ? Cast<T>(value) : input[src];
    }
}

std::shared_ptr<Tensor> MaskImpl(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &mask,
                                 float value) {
    CheckFloatTensor(input);
    CheckTensor(mask);
    CHECK(input->GetDevice() == mask->GetDevice());
    CHECK(mask->Dtype() == DataType::kFLOAT32 || mask->Dtype() == DataType::kBFLOAT16
          || mask->Dtype() == DataType::kBOOL || mask->Dtype() == DataType::kUINT8)
        << "Unsupported Iluvatar mask dtype";
    const auto &dims = input->Dims();
    auto shape = mask->Dims();
    CHECK_LE(shape.size(), dims.size());
    // Match MACA's trailing-axis priority. A leading mask such as [B,T]
    // on [B,T,C] needs trailing unit axes before normal broadcasting.
    const size_t padding = dims.size() - shape.size();
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] != 1 && shape[i] != dims[i + padding]) {
            shape.resize(dims.size(), 1);
            break;
        }
    }
    const auto plan = MakeBroadcastPlan(dims, shape);
    CHECK(plan.dims == dims) << "Mask cannot expand the input";
    auto output = Allocate(input, dims);
    if (plan.count == 0) {
        return output;
    }
    const auto blocks = Blocks(plan.count);
    const auto stream = GetIluvatarStream(input->GetDevice());
    using Inputs = DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16>;
    using Masks = DataTypeList<DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kBOOL, DataType::kUINT8>;
    DispatchIluvatarFunc<Inputs, Masks>(
        {input->Dtype(), mask->Dtype()},
        [=]<typename T, typename M>() {
            MaskKernel<<<blocks, kThreads, 0, stream>>>(static_cast<const T *>(input->DataPtr()),
                                                       static_cast<const M *>(mask->DataPtr()),
                                                       static_cast<T *>(output->DataPtr()), plan.count, plan.index,
                                                       value);
        },
        "Iluvatar Mask");
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
    return output;
}

} // namespace

std::shared_ptr<Tensor> SliceForward(std::shared_ptr<Tensor> input, std::vector<int64_t> starts,
                                     std::vector<int64_t> ends, std::vector<int64_t> steps) {
    CheckTensor(input);
    const auto plan = MakeSlicePlan(input->Dims(), starts, ends, steps);
    auto output = Allocate(input, plan.dims);
    CopyRegion(input, output, plan.index, false);
    return output;
}

std::shared_ptr<Tensor> SliceBackward(std::shared_ptr<Tensor> grad_output, std::shared_ptr<Tensor> input,
                                      std::vector<int64_t> starts, std::vector<int64_t> ends,
                                      std::vector<int64_t> steps) {
    CheckTensor(input);
    CheckCompatible(input, grad_output);
    const auto plan = MakeSlicePlan(input->Dims(), starts, ends, steps);
    CHECK(grad_output->Dims() == plan.dims);
    auto grad_input = Allocate(input, input->Dims());
    if (grad_output->NumElements() != input->NumElements()) {
        grad_input->Fill(0.0f);
    }
    CopyRegion(grad_output, grad_input, plan.index, true);
    return grad_input;
}

std::shared_ptr<Tensor> TransposeForward(std::shared_ptr<Tensor> input, int64_t dim0, int64_t dim1) {
    return TransposeImpl(input, dim0, dim1);
}

std::shared_ptr<Tensor> TransposeBackward(std::shared_ptr<Tensor> grad_output, int64_t dim0, int64_t dim1) {
    return TransposeImpl(grad_output, dim0, dim1);
}

std::shared_ptr<Tensor> MaskForward(std::shared_ptr<Tensor> input, std::shared_ptr<Tensor> mask, float value) {
    return MaskImpl(input, mask, value);
}

std::shared_ptr<Tensor> MaskBackward(std::shared_ptr<Tensor> grad_output, std::shared_ptr<Tensor> mask) {
    return MaskImpl(grad_output, mask, 0.0f);
}

std::shared_ptr<Tensor> TrilForward(std::shared_ptr<Tensor> input, int64_t diagonal) {
    return Triangle<false>(input, diagonal);
}

std::shared_ptr<Tensor> TrilBackward(std::shared_ptr<Tensor> grad_output, int64_t diagonal) {
    return Triangle<false>(grad_output, diagonal);
}

std::shared_ptr<Tensor> TriuForward(std::shared_ptr<Tensor> input, int64_t diagonal) {
    return Triangle<true>(input, diagonal);
}

std::shared_ptr<Tensor> TriuBackward(std::shared_ptr<Tensor> grad_output, int64_t diagonal) {
    return Triangle<true>(grad_output, diagonal);
}

// Repeat interleaves a zero-stride axis just inside dim. Unlike a slice,
// several outputs map to each input, so backward must sum their gradients.
std::shared_ptr<Tensor> RepeatInterleaveForward(std::shared_ptr<Tensor> input, int64_t repeat, int64_t dim) {
    CheckTensor(input);
    auto dims = input->Dims();
    const size_t axis = Axis(dim, dims.size());
    CHECK_GT(repeat, 0);
    CHECK_LE(dims[axis], std::numeric_limits<int>::max() / repeat);
    dims[axis] *= repeat;
    auto output = Allocate(input, dims);
    if (output->NumElements()) {
        const int inner = InnerSize(dims, axis);
        TransformIndex index{};
        index.Append(inner, 1);
        index.Append(repeat, 0);
        index.Append(input->NumElements() / inner, inner);
        CopyRegion(input, output, index, false);
    }
    return output;
}

std::shared_ptr<Tensor> RepeatInterleaveBackward(std::shared_ptr<Tensor> grad_output,
                                                 std::vector<int64_t> input_dims, int64_t dim) {
    CheckFloatTensor(grad_output);
    const auto &dims = grad_output->Dims();
    CHECK_EQ(input_dims.size(), dims.size());
    const size_t axis = Axis(dim, dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i != axis) {
            CHECK_EQ(input_dims[i], dims[i]);
        }
    }
    const int64_t width = input_dims[axis];
    CHECK_GE(width, 0);
    CHECK(width == 0 ? dims[axis] == 0 : (dims[axis] >= width && dims[axis] % width == 0));
    auto grad_input = Allocate(grad_output, input_dims);
    const int count = grad_input->NumElements();
    if (!count) {
        return grad_input;
    }
    const int inner = InnerSize(dims, axis);
    const int repeat = dims[axis] / width;
    const auto blocks = Blocks(count);
    const auto stream = GetIluvatarStream(grad_output->GetDevice());
    DispatchIluvatarFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        grad_output->Dtype(),
        [=]<typename T>() {
            RepeatGradKernel<<<blocks, kThreads, 0, stream>>>(static_cast<const T *>(grad_output->DataPtr()),
                                                             static_cast<T *>(grad_input->DataPtr()), count, inner,
                                                             repeat);
        },
        "Iluvatar RepeatInterleaveBackward");
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
    return grad_input;
}

std::vector<std::shared_ptr<Tensor>> SplitForward(std::shared_ptr<Tensor> input, int64_t split_size, int dim) {
    CheckTensor(input);
    const auto shapes = SplitShapes(input->Dims(), split_size, dim);
    if (shapes.empty()) {
        return {};
    }
    return Separate(input, shapes, dim, false);
}

std::shared_ptr<Tensor> SplitBackward(std::vector<int64_t> input_dims, int64_t split_size, int dim,
                                      std::vector<std::shared_ptr<Tensor>> grad_outputs) {
    CheckedNumel(input_dims);
    const auto shapes = SplitShapes(input_dims, split_size, dim);
    CHECK_EQ(shapes.size(), grad_outputs.size());
    for (size_t i = 0; i < shapes.size(); ++i) {
        CHECK(grad_outputs[i] && grad_outputs[i]->Dims() == shapes[i]);
    }
    return Join(grad_outputs, dim, false);
}

std::shared_ptr<Tensor> StackForward(std::vector<std::shared_ptr<Tensor>> inputs, int64_t dim) {
    return Join(inputs, dim, true);
}

std::vector<std::shared_ptr<Tensor>> StackBackward(std::vector<int64_t> input_dims, int64_t dim,
                                                   std::shared_ptr<Tensor> grad_output) {
    CheckTensor(grad_output);
    const auto &dims = grad_output->Dims();
    const auto n = dims[Axis(dim, dims.size())];
    return Separate(grad_output, std::vector<std::vector<int64_t>>(n, input_dims), dim, true);
}

std::shared_ptr<Tensor> ConcatForward(std::vector<std::shared_ptr<Tensor>> inputs, int64_t dim) {
    return Join(inputs, dim, false);
}

std::vector<std::shared_ptr<Tensor>> ConcatBackward(std::shared_ptr<Tensor> grad_output,
                                                    std::vector<std::vector<int64_t>> input_dims, int64_t dim) {
    CheckTensor(grad_output);
    return Separate(grad_output, input_dims, dim, false);
}

REGISTER_KERNEL(kDevice, SliceForward, infini_train::kernels::iluvatar::SliceForward)
REGISTER_KERNEL(kDevice, SliceBackward, infini_train::kernels::iluvatar::SliceBackward)
REGISTER_KERNEL(kDevice, TransposeForward, infini_train::kernels::iluvatar::TransposeForward)
REGISTER_KERNEL(kDevice, TransposeBackward, infini_train::kernels::iluvatar::TransposeBackward)
REGISTER_KERNEL(kDevice, MaskForward, infini_train::kernels::iluvatar::MaskForward)
REGISTER_KERNEL(kDevice, MaskBackward, infini_train::kernels::iluvatar::MaskBackward)
REGISTER_KERNEL(kDevice, TrilForward, infini_train::kernels::iluvatar::TrilForward)
REGISTER_KERNEL(kDevice, TrilBackward, infini_train::kernels::iluvatar::TrilBackward)
REGISTER_KERNEL(kDevice, TriuForward, infini_train::kernels::iluvatar::TriuForward)
REGISTER_KERNEL(kDevice, TriuBackward, infini_train::kernels::iluvatar::TriuBackward)
REGISTER_KERNEL(kDevice, RepeatInterleaveForward, infini_train::kernels::iluvatar::RepeatInterleaveForward)
REGISTER_KERNEL(kDevice, RepeatInterleaveBackward, infini_train::kernels::iluvatar::RepeatInterleaveBackward)
REGISTER_KERNEL(kDevice, SplitForward, infini_train::kernels::iluvatar::SplitForward)
REGISTER_KERNEL(kDevice, SplitBackward, infini_train::kernels::iluvatar::SplitBackward)
REGISTER_KERNEL(kDevice, StackForward, infini_train::kernels::iluvatar::StackForward)
REGISTER_KERNEL(kDevice, StackBackward, infini_train::kernels::iluvatar::StackBackward)
REGISTER_KERNEL(kDevice, ConcatForward, infini_train::kernels::iluvatar::ConcatForward)
REGISTER_KERNEL(kDevice, ConcatBackward, infini_train::kernels::iluvatar::ConcatBackward)

} // namespace infini_train::kernels::iluvatar
