#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "common/common_iluvatar.h"
#include "runtime/iluvatar_runtime_common.h"

namespace infini_train::kernels::iluvatar {
namespace {

constexpr int kThreads = 256;
constexpr size_t kMaxGridBlocks = 65535;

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

unsigned int GridBlocks(size_t elements) {
    const size_t blocks = (elements + kThreads - 1) / kThreads;
    return static_cast<unsigned int>(std::min(blocks, kMaxGridBlocks));
}

template <typename T>
__global__ void EmbeddingForwardKernel(const int64_t *indices, T *output, const T *weight, size_t output_elements,
                                        size_t embedding_dim, int64_t vocab_size) {
    const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t output_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         output_index < output_elements; output_index += grid_stride) {
        const size_t token_index = output_index / embedding_dim;
        const size_t channel = output_index % embedding_dim;
        const int64_t token_id = indices[token_index];
        if (token_id < 0 || token_id >= vocab_size) {
            output[output_index] = T(0);
            continue;
        }
        output[output_index] = weight[static_cast<size_t>(token_id) * embedding_dim + channel];
    }
}

template <typename T>
__global__ void EmbeddingBackwardKernel(const int64_t *indices, const T *grad_output, T *grad_weight,
                                        size_t token_count, size_t embedding_dim, int64_t vocab_size) {
    const size_t grid_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t token_index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; token_index < token_count;
         token_index += grid_stride) {
        const int64_t token_id = indices[token_index];
        if (token_id < 0 || token_id >= vocab_size) {
            continue;
        }

        const size_t weight_offset = static_cast<size_t>(token_id) * embedding_dim;
        const size_t grad_output_offset = token_index * embedding_dim;
        for (size_t channel = 0; channel < embedding_dim; ++channel) {
            atomicAdd(&grad_weight[weight_offset + channel], grad_output[grad_output_offset + channel]);
        }
    }
}

} // namespace

std::shared_ptr<Tensor> EmbeddingForward(const std::shared_ptr<Tensor> &input,
                                         const std::shared_ptr<Tensor> &weight) {
    CHECK(input && weight);
    CHECK_EQ(input->Dtype(), DataType::kINT64) << "Iluvatar Embedding indices must be int64";
    CHECK_EQ(weight->Dims().size(), 2) << "Iluvatar Embedding weight must be rank 2";
    CHECK(input->GetDevice() == weight->GetDevice());
    CHECK(input->IsContiguous() && weight->IsContiguous())
        << "Iluvatar Embedding requires contiguous input and weight";
    CheckFp32(weight->Dtype(), "Iluvatar EmbeddingForward");

    const int64_t vocab_size = weight->Dims()[0];
    const int64_t embedding_dim64 = weight->Dims()[1];
    CHECK_GT(vocab_size, 0);
    CHECK_GT(embedding_dim64, 0);
    CHECK_LE(embedding_dim64, static_cast<int64_t>(std::numeric_limits<int>::max()));

    const size_t embedding_dim = static_cast<size_t>(embedding_dim64);
    auto output_dims = input->Dims();
    output_dims.push_back(embedding_dim64);
    auto output = std::make_shared<Tensor>(output_dims, weight->Dtype(), input->GetDevice());
    const size_t output_elements = output->NumElements();
    if (output_elements == 0) {
        return output;
    }

    const auto stream = GetIluvatarStream(input->GetDevice());
    EmbeddingForwardKernel<float><<<GridBlocks(output_elements), kThreads, 0, stream>>>(
        static_cast<const int64_t *>(input->DataPtr()), static_cast<float *>(output->DataPtr()),
        static_cast<const float *>(weight->DataPtr()), output_elements, embedding_dim, vocab_size);
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
    return output;
}

std::shared_ptr<Tensor> EmbeddingBackward(const std::shared_ptr<Tensor> &input,
                                          const std::vector<int64_t> &weight_dims,
                                          const std::shared_ptr<Tensor> &grad_output) {
    CHECK(input && grad_output);
    CHECK_EQ(input->Dtype(), DataType::kINT64) << "Iluvatar Embedding indices must be int64";
    CHECK_EQ(weight_dims.size(), 2) << "Iluvatar Embedding weight must be rank 2";
    CHECK(input->GetDevice() == grad_output->GetDevice());
    CHECK(input->IsContiguous() && grad_output->IsContiguous())
        << "Iluvatar EmbeddingBackward requires contiguous tensors";
    CheckFp32(grad_output->Dtype(), "Iluvatar EmbeddingBackward");

    const int64_t vocab_size = weight_dims[0];
    const int64_t embedding_dim64 = weight_dims[1];
    CHECK_GT(vocab_size, 0);
    CHECK_GT(embedding_dim64, 0);
    CHECK_LE(embedding_dim64, static_cast<int64_t>(std::numeric_limits<int>::max()));
    CHECK_EQ(input->Dims().size() + 1, grad_output->Dims().size());
    for (size_t dimension = 0; dimension < input->Dims().size(); ++dimension) {
        CHECK_EQ(input->Dims()[dimension], grad_output->Dims()[dimension]);
    }
    CHECK_EQ(grad_output->Dims().back(), embedding_dim64);

    auto grad_weight = std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32, grad_output->GetDevice());
    grad_weight->Fill(0.0F);
    const size_t token_count = input->NumElements();
    if (token_count == 0) {
        return grad_weight;
    }

    const auto stream = GetIluvatarStream(input->GetDevice());
    EmbeddingBackwardKernel<float><<<GridBlocks(token_count), kThreads, 0, stream>>>(
        static_cast<const int64_t *>(input->DataPtr()), static_cast<const float *>(grad_output->DataPtr()),
        static_cast<float *>(grad_weight->DataPtr()), token_count, static_cast<size_t>(embedding_dim64), vocab_size);
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
    return grad_weight;
}

} // namespace infini_train::kernels::iluvatar

namespace infini_train::kernels::iluvatar {

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, EmbeddingForward,
                infini_train::kernels::iluvatar::EmbeddingForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, EmbeddingBackward,
                infini_train::kernels::iluvatar::EmbeddingBackward)

} // namespace infini_train::kernels::iluvatar
