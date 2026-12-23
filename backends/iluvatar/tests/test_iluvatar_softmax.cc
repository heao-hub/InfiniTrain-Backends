#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include <glog/logging.h>
#include <gtest/gtest.h>

#include "infini_train/include/autograd/softmax.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"

namespace {

using infini_train::BF16;
using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
using infini_train::core::GetDeviceGuardImpl;
constexpr auto kFp32 = DataType::kFLOAT32;
constexpr auto kBf16 = DataType::kBFLOAT16;

struct SoftmaxCase {
    std::vector<int64_t> dims;
    int64_t dim;
    std::vector<float> logits;
    std::vector<float> upstream;
};

struct Result {
    std::vector<float> output;
    std::vector<float> grad_input;
};

SoftmaxCase MakeCase(const std::vector<int64_t> &dims, int64_t dim) {
    const size_t count = std::accumulate(dims.begin(), dims.end(), size_t{1}, std::multiplies<size_t>());
    SoftmaxCase data{dims, dim, std::vector<float>(count), std::vector<float>(count)};
    for (size_t i = 0; i < count; ++i) {
        data.logits[i] = static_cast<float>(static_cast<int>((i * 17 + 3) % 43) - 21) * 0.25F;
        data.upstream[i] = static_cast<float>(static_cast<int>((i * 7 + 5) % 31) - 15) * 0.125F;
    }
    return data;
}

std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &values, const std::vector<int64_t> &dims, Device device,
                                   DataType dtype) {
    if (values.empty()) {
        return std::make_shared<Tensor>(dims, dtype, device);
    }
    auto tensor = std::make_shared<Tensor>(values.data(), dims, kFp32, device);
    return dtype == kFp32 ? tensor : std::make_shared<Tensor>(tensor->To(dtype));
}

std::vector<float> ToHost(const std::shared_ptr<Tensor> &tensor) {
    if (tensor->NumElements() == 0) {
        return {};
    }
    const auto device = tensor->GetDevice();
    Tensor host = tensor->To(Device());
    if (device.type() != Device::DeviceType::kCPU) {
        GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    }
    if (host.Dtype() == kBf16) {
        const auto *values = static_cast<const BF16 *>(host.DataPtr());
        std::vector<float> result(host.NumElements());
        std::transform(values, values + result.size(), result.begin(), [](BF16 x) { return static_cast<float>(x); });
        return result;
    }
    CHECK(host.Dtype() == kFp32);
    const auto *values = static_cast<const float *>(host.DataPtr());
    return {values, values + host.NumElements()};
}

Result RunSoftmax(Device device, const SoftmaxCase &data, DataType dtype = kFp32, DataType grad_dtype = kFp32) {
    auto input = MakeTensor(data.logits, data.dims, device, dtype);
    auto upstream = MakeTensor(data.upstream, data.dims, device, grad_dtype);
    input->RequiresGrad();
    std::shared_ptr<Tensor> output;
    std::shared_ptr<Tensor> dx;
    if (dtype == grad_dtype) {
        output = infini_train::nn::function::Softmax(input, data.dim);
        output->Backward(upstream);
        dx = input->grad();
    } else {
        // Tensor::Backward requires matching dtypes. Exercise the promoted
        // kernel through the same Function and its saved output instead.
        auto fn = std::make_shared<infini_train::autograd::Softmax>(data.dim);
        output = fn->Apply({input})[0];
        dx = fn->Backward({upstream})[0];
    }
    CHECK(output && dx);
    EXPECT_EQ(output->Dims(), data.dims);
    EXPECT_EQ(dx->Dims(), data.dims);
    EXPECT_EQ(output->GetDevice(), device);
    EXPECT_EQ(dx->GetDevice(), device);
    EXPECT_EQ(output->Dtype(), dtype);
    EXPECT_EQ(dx->Dtype(), dtype == grad_dtype ? dtype : kFp32);
    // No synchronization between forward and backward.
    return {ToHost(output), ToHost(dx)};
}

void ExpectNear(const std::vector<float> &actual, const std::vector<float> &expected, const char *name) {
    ASSERT_EQ(actual.size(), expected.size()) << name;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double max_scaled = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        ASSERT_TRUE(std::isfinite(actual[i]) && std::isfinite(expected[i])) << name << " element=" << i;
        const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
        const double magnitude = std::abs(static_cast<double>(expected[i]));
        max_abs = std::max(max_abs, error);
        max_rel = std::max(max_rel, error / std::max(1e-12, magnitude));
        const double scaled = error / (2e-6 + 2e-5 * magnitude);
        if (scaled > max_scaled) {
            max_scaled = scaled;
            worst = i;
        }
    }
    std::cout << "[Softmax] " << name << " max_abs=" << max_abs << " max_rel=" << max_rel << '\n';
    if (max_scaled > 1.0) {
        ADD_FAILURE() << name << " element=" << worst << " actual=" << actual[worst] << " expected=" << expected[worst]
                      << " error_over_tolerance=" << max_scaled;
    }
}

class IluvatarSoftmaxTest : public testing::Test {
protected:
    const Device device_{Device::DeviceType::kPrivateUse1, 0};

    void SetUp() override {
        auto *impl = GetDeviceGuardImpl(device_.type());
        ASSERT_NE(impl, nullptr);
        ASSERT_GT(impl->DeviceCount(), 0);
    }

    Result CheckFp32(const SoftmaxCase &data) const {
        const auto cpu = RunSoftmax(Device(), data);
        const auto actual = RunSoftmax(device_, data);
        ExpectNear(actual.output, cpu.output, "output");
        ExpectNear(actual.grad_input, cpu.grad_input, "grad_input");
        return actual;
    }
};

TEST_F(IluvatarSoftmaxTest, EqualLogitsHaveAnalyticGradient) {
    const auto actual = CheckFp32({{4}, -1, {7, 7, 7, 7}, {1, 2, 3, 4}});
    ExpectNear(actual.output, {0.25F, 0.25F, 0.25F, 0.25F}, "uniform output");
    ExpectNear(actual.grad_input, {-0.375F, -0.125F, 0.125F, 0.375F}, "uniform dx");
}

TEST_F(IluvatarSoftmaxTest, PositiveAndNegativeAxesMatchCpu) {
    for (const int64_t dim : {0, 1, 2, -1, -2, -3}) {
        SCOPED_TRACE(dim);
        CheckFp32(MakeCase({2, 3, 5}, dim));
    }
}

TEST_F(IluvatarSoftmaxTest, LongAxesIncludeTheTail) {
    auto data = MakeCase({2, 257, 3}, 1);
    data.logits[256 * 3] = 9.0F; // The maximum lies past the first 256 lanes.
    CheckFp32(data);
    CheckFp32(MakeCase({2, 1025}, -1));
}

TEST_F(IluvatarSoftmaxTest, MoreSlicesThanGridBlocks) { CheckFp32(MakeCase({2, 65537}, 0)); }

TEST_F(IluvatarSoftmaxTest, LargeOffsetsPreserveProbabilitiesAndGradients) {
    const auto actual = CheckFp32({{2, 3}, 1, {9999, 10000, 10001, -10001, -10000, -9999}, {1, -2, 3, 1, -2, 3}});
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(actual.output[i], actual.output[3 + i], 2e-6F);
        EXPECT_NEAR(actual.grad_input[i], actual.grad_input[3 + i], 2e-6F);
    }
}

TEST_F(IluvatarSoftmaxTest, CausalAttentionMasksHaveZeroProbabilityAndGradient) {
    // Supply already-masked [batch, heads, query, key] scores, independent of MaskedFill.
    auto data = MakeCase({1, 2, 4, 4}, -1);
    for (size_t i = 0; i < data.logits.size(); ++i) {
        if (i % 4 > (i / 4) % 4) {
            data.logits[i] = i < 16 ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::lowest();
        }
    }
    const auto actual = CheckFp32(data);
    for (size_t row = 0; row < 8; ++row) {
        double sum = 0.0;
        double grad_sum = 0.0;
        for (size_t col = 0; col < 4; ++col) {
            const auto i = row * 4 + col;
            sum += actual.output[i];
            grad_sum += actual.grad_input[i];
            if (col > row % 4) {
                EXPECT_EQ(actual.output[i], 0.0F);
                EXPECT_EQ(actual.grad_input[i], 0.0F);
            }
        }
        EXPECT_NEAR(sum, 1.0, 2e-6);
        EXPECT_NEAR(grad_sum, 0.0, 2e-6);
    }
}

TEST_F(IluvatarSoftmaxTest, AllNegativeInfinityMatchesCpuNaNs) {
    auto data = MakeCase({2, 3}, -1);
    std::fill_n(data.logits.begin(), 3, -std::numeric_limits<float>::infinity());
    const auto cpu = RunSoftmax(Device(), data);
    const auto actual = RunSoftmax(device_, data);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_TRUE(std::isnan(cpu.output[i]) && std::isnan(actual.output[i]));
        EXPECT_TRUE(std::isnan(cpu.grad_input[i]) && std::isnan(actual.grad_input[i]));
        EXPECT_NEAR(actual.output[3 + i], cpu.output[3 + i], 2e-6F);
        EXPECT_NEAR(actual.grad_input[3 + i], cpu.grad_input[3 + i], 2e-6F);
    }
}

TEST_F(IluvatarSoftmaxTest, SingletonAxisHasZeroGradient) {
    const auto actual = CheckFp32(MakeCase({2, 1, 3}, 1));
    ExpectNear(actual.output, std::vector<float>(6, 1.0F), "singleton output");
    ExpectNear(actual.grad_input, std::vector<float>(6, 0.0F), "singleton dx");
}

TEST_F(IluvatarSoftmaxTest, EmptyOuterAxisOrInnerSkipsLaunch) {
    // The pinned CPU implementation reads the first logit even for a zero-width axis.
    for (const auto &dims : std::vector<std::vector<int64_t>>{{0, 3, 5}, {2, 0, 5}, {2, 3, 0}}) {
        const auto actual = RunSoftmax(device_, MakeCase(dims, 1));
        EXPECT_TRUE(actual.output.empty());
        EXPECT_TRUE(actual.grad_input.empty());
    }
    GetDeviceGuardImpl(device_.type())->SynchronizeDevice(device_);
}

TEST_F(IluvatarSoftmaxTest, BFloat16AndMixedGradientsUseSavedProbabilities) {
    // All inputs are exactly representable in BF16. Use the FP32 CPU forward
    // and round only the stored probabilities and final BF16 input gradients.
    const auto data = MakeCase({2, 5}, -1);
    const auto cpu = RunSoftmax(Device(), data);
    for (const auto dtype : {kBf16, kFp32}) {
        for (const auto grad_dtype : {kBf16, kFp32}) {
            if (dtype == kFp32 && grad_dtype == kFp32) {
                continue;
            }
            SCOPED_TRACE(static_cast<int>(dtype));
            SCOPED_TRACE(static_cast<int>(grad_dtype));
            const auto actual = RunSoftmax(device_, data, dtype, grad_dtype);
            auto expected = cpu.output;
            if (dtype == kBf16) {
                for (auto &value : expected) { value = static_cast<float>(BF16(value)); }
            }
            ExpectNear(actual.output, expected, "output");
            std::vector<float> dx(expected.size());
            for (size_t base = 0; base < dx.size(); base += 5) {
                double dot = 0.0;
                for (size_t i = base; i < base + 5; ++i) { dot += static_cast<double>(expected[i]) * data.upstream[i]; }
                for (size_t i = base; i < base + 5; ++i) {
                    const float grad = static_cast<float>(expected[i] * (data.upstream[i] - dot));
                    dx[i] = dtype == kBf16 && grad_dtype == kBf16 ? static_cast<float>(BF16(grad)) : grad;
                }
            }
            ExpectNear(actual.grad_input, dx, "grad_input");
        }
    }
}

} // namespace
