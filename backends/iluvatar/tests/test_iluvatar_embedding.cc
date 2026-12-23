#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <glog/logging.h>
#include <gtest/gtest.h>

#include "infini_train/include/autograd/sparse.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace {

using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
using infini_train::core::GetDeviceGuardImpl;

constexpr Device::DeviceType kIluvatarDevice = Device::DeviceType::kPrivateUse1;
constexpr int64_t kVocabSize = 7;
constexpr int64_t kEmbeddingDim = 4;

std::shared_ptr<Tensor> MakeFloatTensor(const std::vector<float> &values, const std::vector<int64_t> &dims,
                                        Device device, bool requires_grad = false) {
    auto host = std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32);
    auto tensor = std::make_shared<Tensor>(host->To(device));
    if (requires_grad) {
        tensor->RequiresGrad();
    }
    return tensor;
}

std::shared_ptr<Tensor> MakeIndexTensor(const std::vector<int64_t> &values, const std::vector<int64_t> &dims,
                                        Device device) {
    auto host = std::make_shared<Tensor>(dims, DataType::kINT64);
    std::copy(values.begin(), values.end(), static_cast<int64_t *>(host->DataPtr()));
    return std::make_shared<Tensor>(host->To(device));
}

std::vector<float> ToHost(const std::shared_ptr<Tensor> &tensor) {
    CHECK(tensor);
    const auto device = tensor->GetDevice();
    if (device.type() != Device::DeviceType::kCPU) {
        GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    }
    Tensor host = tensor->To(Device());
    if (device.type() != Device::DeviceType::kCPU) {
        GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    }
    const auto *data = static_cast<const float *>(host.DataPtr());
    return {data, data + host.NumElements()};
}

void ExpectVectorNear(const std::vector<float> &actual, const std::vector<float> &expected, float atol, float rtol,
                      const std::string &name) {
    ASSERT_EQ(actual.size(), expected.size()) << name;
    for (size_t index = 0; index < expected.size(); ++index) {
        EXPECT_NEAR(actual[index], expected[index], atol + rtol * std::fabs(expected[index]))
            << name << " element=" << index;
    }
}

struct EmbeddingResult {
    std::vector<int64_t> output_dims;
    std::vector<int64_t> grad_weight_dims;
    std::vector<float> output;
    std::vector<float> grad_weight;
};

EmbeddingResult RunEmbedding(Device device) {
    const std::vector<int64_t> input_dims = {2, 3, 2};
    const std::vector<int64_t> indices = {
        1, 4, 2,
        1, 0, 4,
        3, 3, 2,
        0, 5, 5,
    };
    std::vector<float> weight_values(kVocabSize * kEmbeddingDim);
    for (size_t index = 0; index < weight_values.size(); ++index) {
        weight_values[index] = static_cast<float>(static_cast<int>(index * 7 % 23) - 11) * 0.1F;
    }
    std::vector<float> upstream_values(2 * 3 * 2 * kEmbeddingDim);
    for (size_t index = 0; index < upstream_values.size(); ++index) {
        upstream_values[index] = static_cast<float>(static_cast<int>(index * 5 % 19) - 9) * 0.07F;
    }

    auto input = MakeIndexTensor(indices, input_dims, device);
    auto weight = MakeFloatTensor(weight_values, {kVocabSize, kEmbeddingDim}, device, true);
    auto upstream = MakeFloatTensor(upstream_values, {2, 3, 2, kEmbeddingDim}, device);
    auto output = std::make_shared<infini_train::autograd::Embedding>()->Apply({input, weight})[0];
    output->Backward(upstream);

    if (device.type() != Device::DeviceType::kCPU) {
        GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    }
    return {
        .output_dims = output->Dims(),
        .grad_weight_dims = weight->grad()->Dims(),
        .output = ToHost(output),
        .grad_weight = ToHost(weight->grad()),
    };
}

TEST(IluvatarEmbeddingTest, ForwardAndBackwardMatchesCpuWithRepeatedIndices) {
    const Device iluvatar(kIluvatarDevice, 0);
    auto *impl = GetDeviceGuardImpl(kIluvatarDevice);
    ASSERT_NE(impl, nullptr);
    ASSERT_GT(impl->DeviceCount(), 0);

    const auto cpu = RunEmbedding(Device());
    const auto device = RunEmbedding(iluvatar);

    EXPECT_EQ(device.output_dims, std::vector<int64_t>({2, 3, 2, kEmbeddingDim}));
    EXPECT_EQ(device.grad_weight_dims, std::vector<int64_t>({kVocabSize, kEmbeddingDim}));
    EXPECT_EQ(device.output_dims, cpu.output_dims);
    EXPECT_EQ(device.grad_weight_dims, cpu.grad_weight_dims);
    ExpectVectorNear(device.output, cpu.output, 2e-6F, 2e-5F, "embedding output");
    ExpectVectorNear(device.grad_weight, cpu.grad_weight, 2e-6F, 2e-5F, "embedding grad_weight");

    // Token 6 is not present in the input, so its gradient must remain zero.
    for (int64_t channel = 0; channel < kEmbeddingDim; ++channel) {
        EXPECT_FLOAT_EQ(device.grad_weight[kVocabSize * kEmbeddingDim - kEmbeddingDim + channel], 0.0F)
            << "unused row channel=" << channel;
    }
}

} // namespace
