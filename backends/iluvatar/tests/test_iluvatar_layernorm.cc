#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <glog/logging.h>
#include <gtest/gtest.h>

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace {

using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
using infini_train::core::GetDeviceGuardImpl;

struct LayerNormCase {
    std::vector<int64_t> dims;
    std::vector<float> input;
    std::vector<float> weight;
    std::vector<float> bias;
    std::vector<float> upstream;
    float eps = 1e-5F;
};

struct LayerNormResult {
    std::vector<float> output;
    std::vector<float> mean;
    std::vector<float> rstd;
    std::vector<float> grad_input;
    std::vector<float> grad_weight;
    std::vector<float> grad_bias;
};

LayerNormCase MakeCase(int64_t batch, int64_t seq, int64_t channels, int64_t weight_tail = 0, int64_t bias_tail = 0) {
    LayerNormCase data;
    data.dims = {batch, seq, channels};
    data.input.resize(batch * seq * channels);
    data.upstream.resize(data.input.size());
    data.weight.resize(channels + weight_tail);
    data.bias.resize(channels + bias_tail);
    for (size_t i = 0; i < data.input.size(); ++i) {
        data.input[i] = static_cast<float>(static_cast<int>((i * 11 + i / channels) % 31) - 15) * 0.125F;
        data.upstream[i] = static_cast<float>(static_cast<int>((i * 3 + 7) % 19) - 9) * 0.0625F;
    }
    for (size_t i = 0; i < data.weight.size(); ++i) {
        data.weight[i] = static_cast<float>(static_cast<int>(i * 7 % 13) - 6) * 0.25F;
    }
    for (size_t i = 0; i < data.bias.size(); ++i) {
        data.bias[i] = static_cast<float>(static_cast<int>(i * 5 % 11) - 5) * 0.125F;
    }
    return data;
}

std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &values, const std::vector<int64_t> &dims, Device device,
                                   bool requires_grad = false) {
    auto host = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
    CHECK_EQ(host->NumElements(), values.size());
    if (!values.empty()) {
        std::copy(values.begin(), values.end(), static_cast<float *>(host->DataPtr()));
    }
    auto tensor = std::make_shared<Tensor>(host->To(device));
    if (requires_grad) {
        tensor->RequiresGrad();
    }
    return tensor;
}

std::vector<float> ToHost(const std::shared_ptr<Tensor> &tensor) {
    CHECK(tensor) << "LayerNorm must produce every requested gradient";
    EXPECT_EQ(tensor->Dtype(), DataType::kFLOAT32);
    if (tensor->NumElements() == 0) {
        return {};
    }
    Tensor host = tensor->To(Device());
    const auto device = tensor->GetDevice();
    if (device.type() != Device::DeviceType::kCPU) {
        GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    }
    const auto *data = static_cast<const float *>(host.DataPtr());
    return {data, data + host.NumElements()};
}

LayerNormResult RunLayerNorm(Device device, const LayerNormCase &data) {
    // Explicitly keep this probe in FP32 even if a caller enabled autocast.
    const infini_train::AutocastGuard autocast(infini_train::AutocastContext{});
    auto input = MakeTensor(data.input, data.dims, device, true);
    auto weight = MakeTensor(data.weight, {static_cast<int64_t>(data.weight.size())}, device, true);
    auto bias = MakeTensor(data.bias, {static_cast<int64_t>(data.bias.size())}, device, true);
    auto upstream = MakeTensor(data.upstream, data.dims, device);
    auto outputs = std::make_shared<infini_train::autograd::LayerNorm>(data.eps)->Apply({input, weight, bias});
    CHECK_EQ(outputs.size(), 3);
    EXPECT_EQ(outputs[0]->Dims(), data.dims);
    const std::vector<int64_t> stats_dims = {data.dims[0], data.dims[1]};
    EXPECT_EQ(outputs[1]->Dims(), stats_dims);
    EXPECT_EQ(outputs[2]->Dims(), stats_dims);
    EXPECT_FALSE(outputs[1]->requires_grad());
    EXPECT_FALSE(outputs[2]->requires_grad());

    // Read results only after backward to exercise the stream dependency from
    // forward's saved mean/rstd to both backward kernels.
    outputs[0]->Backward(upstream);
    CHECK(input->grad() && weight->grad() && bias->grad());
    EXPECT_EQ(input->grad()->Dims(), data.dims);
    EXPECT_EQ(weight->grad()->Dims(), weight->Dims());
    EXPECT_EQ(bias->grad()->Dims(), bias->Dims());
    return {ToHost(outputs[0]),    ToHost(outputs[1]),     ToHost(outputs[2]),
            ToHost(input->grad()), ToHost(weight->grad()), ToHost(bias->grad())};
}

void ExpectNear(const std::vector<float> &actual, const std::vector<float> &expected, const std::string &name) {
    constexpr double kAtol = 2e-6;
    constexpr double kRtol = 2e-5;
    ASSERT_EQ(actual.size(), expected.size()) << name;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double max_scaled = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_TRUE(std::isfinite(actual[i]) && std::isfinite(expected[i])) << name << " element=" << i;
        const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
        const double magnitude = std::abs(static_cast<double>(expected[i]));
        max_abs = std::max(max_abs, error);
        max_rel = std::max(max_rel, error / std::max(magnitude, 1e-12));
        const double scaled = error / (kAtol + kRtol * magnitude);
        if (scaled > max_scaled) {
            max_scaled = scaled;
            worst = i;
        }
    }
    std::cout << "[LayerNorm] " << name << " max_abs=" << max_abs << " max_rel=" << max_rel << '\n';
    if (max_scaled > 1.0) {
        ADD_FAILURE() << name << " worst_element=" << worst << " actual=" << actual[worst]
                      << " expected=" << expected[worst] << " max_error_over_tolerance=" << max_scaled;
    }
}

void ExpectResultsNear(const LayerNormResult &actual, const LayerNormResult &expected) {
    ExpectNear(actual.output, expected.output, "output");
    ExpectNear(actual.mean, expected.mean, "mean");
    ExpectNear(actual.rstd, expected.rstd, "rstd");
    ExpectNear(actual.grad_input, expected.grad_input, "grad_input");
    ExpectNear(actual.grad_weight, expected.grad_weight, "grad_weight");
    ExpectNear(actual.grad_bias, expected.grad_bias, "grad_bias");
}

// Independent double-precision reference for numerical stress cases. No
// framework dispatcher or device reduction is involved in this calculation.
LayerNormResult DoubleReference(const LayerNormCase &data) {
    const size_t rows = data.dims[0] * data.dims[1];
    const size_t channels = data.dims[2];
    LayerNormResult result;
    result.output.resize(data.input.size());
    result.mean.resize(rows);
    result.rstd.resize(rows);
    result.grad_input.resize(data.input.size());
    std::vector<double> dweight(data.weight.size(), 0.0);
    std::vector<double> dbias(data.bias.size(), 0.0);
    for (size_t row = 0; row < rows; ++row) {
        const size_t base = row * channels;
        double mean = 0.0;
        for (size_t c = 0; c < channels; ++c) { mean += data.input[base + c]; }
        mean /= channels;
        double variance = 0.0;
        for (size_t c = 0; c < channels; ++c) {
            const double centered = data.input[base + c] - mean;
            variance += centered * centered;
        }
        const double rstd = 1.0 / std::sqrt(variance / channels + data.eps);
        result.mean[row] = static_cast<float>(mean);
        result.rstd[row] = static_cast<float>(rstd);
        double sum_d = 0.0;
        double sum_dn = 0.0;
        for (size_t c = 0; c < channels; ++c) {
            const double norm = (data.input[base + c] - mean) * rstd;
            const double upstream = data.upstream[base + c];
            const double d = upstream * data.weight[c];
            result.output[base + c] = static_cast<float>(norm * data.weight[c] + data.bias[c]);
            sum_d += d;
            sum_dn += d * norm;
            dweight[c] += upstream * norm;
            dbias[c] += upstream;
        }
        for (size_t c = 0; c < channels; ++c) {
            const double norm = (data.input[base + c] - mean) * rstd;
            const double d = static_cast<double>(data.upstream[base + c]) * data.weight[c];
            result.grad_input[base + c] = static_cast<float>(rstd * (d - sum_d / channels - norm * sum_dn / channels));
        }
    }
    result.grad_weight.assign(dweight.begin(), dweight.end());
    result.grad_bias.assign(dbias.begin(), dbias.end());
    return result;
}

class IluvatarLayerNormTest : public testing::Test {
protected:
    const Device device_{Device::DeviceType::kPrivateUse1, 0};

    void SetUp() override {
        auto *impl = GetDeviceGuardImpl(device_.type());
        ASSERT_NE(impl, nullptr);
        ASSERT_GT(impl->DeviceCount(), 0);
    }

    void TearDown() override {
        // Local tensors have been released: also surface queued async frees.
        auto *impl = GetDeviceGuardImpl(device_.type());
        if (impl != nullptr && impl->DeviceCount() > 0) {
            impl->SynchronizeDevice(device_);
        }
    }
};

TEST_F(IluvatarLayerNormTest, ForwardAndBackwardMatchesCpu) {
    const auto data = MakeCase(2, 3, 5);
    ExpectResultsNear(RunLayerNorm(device_, data), RunLayerNorm(Device(), data));
}

TEST_F(IluvatarLayerNormTest, InputGradientUsesPerChannelProjection) {
    auto data = MakeCase(1, 1, 4);
    data.input = {-1.0F, 0.0F, 0.0F, 1.0F};
    data.weight.assign(4, 1.0F);
    data.upstream = data.input;
    data.eps = 0.5F;
    // mean=0, rstd=1, mean(dnorm)=0, mean(dnorm * normalized)=0.5.
    const auto actual = RunLayerNorm(device_, data);
    ExpectNear(actual.grad_input, {-0.5F, 0.0F, 0.0F, 0.5F}, "projection dx");
    ExpectResultsNear(actual, RunLayerNorm(Device(), data));
}

TEST_F(IluvatarLayerNormTest, FeaturesBeyondOneBlockMatchCpu) {
    const auto data = MakeCase(1, 3, 257);
    ExpectResultsNear(RunLayerNorm(device_, data), RunLayerNorm(Device(), data));
}

TEST_F(IluvatarLayerNormTest, ParameterReductionBeyondOneBlockMatchesCpu) {
    const auto data = MakeCase(1, 257, 7);
    ExpectResultsNear(RunLayerNorm(device_, data), RunLayerNorm(Device(), data));
}

TEST_F(IluvatarLayerNormTest, SingleFeatureHasZeroInputAndWeightGradients) {
    auto data = MakeCase(2, 2, 1);
    data.eps = 1e-3F;
    const auto actual = RunLayerNorm(device_, data);
    ExpectResultsNear(actual, RunLayerNorm(Device(), data));
    ExpectNear(actual.output, std::vector<float>(4, data.bias[0]), "single-feature output");
    ExpectNear(actual.grad_input, std::vector<float>(4, 0.0F), "single-feature dx");
    ExpectNear(actual.grad_weight, {0.0F}, "single-feature dweight");
}

TEST_F(IluvatarLayerNormTest, ConstantRowsUseEpsilon) {
    auto data = MakeCase(1, 2, 5);
    std::fill(data.input.begin(), data.input.end(), 3.25F);
    data.eps = 0.25F;
    const auto actual = RunLayerNorm(device_, data);
    ExpectResultsNear(actual, RunLayerNorm(Device(), data));
    ExpectResultsNear(actual, DoubleReference(data));
    ExpectNear(actual.rstd, {2.0F, 2.0F}, "constant-row rstd");
    ExpectNear(actual.grad_weight, std::vector<float>(5, 0.0F), "constant-row dweight");
}

TEST_F(IluvatarLayerNormTest, LargeOffsetSmallVarianceMatchesDoubleReference) {
    auto data = MakeCase(1, 2, 4);
    // Exactly representable offsets isolate variance cancellation from input
    // quantization and mean summation noise.
    data.input = {8191.75F, 8191.875F, 8192.125F, 8192.25F, -8192.25F, -8192.125F, -8191.875F, -8191.75F};
    const auto actual = RunLayerNorm(device_, data);
    ExpectResultsNear(actual, DoubleReference(data));
    ExpectResultsNear(actual, RunLayerNorm(Device(), data));
}

TEST_F(IluvatarLayerNormTest, UnusedAffineSuffixHasZeroGradient) {
    const auto data = MakeCase(2, 3, 5, 2, 3);
    const auto actual = RunLayerNorm(device_, data);
    ExpectResultsNear(actual, RunLayerNorm(Device(), data));
    EXPECT_FLOAT_EQ(actual.grad_weight[5], 0.0F);
    EXPECT_FLOAT_EQ(actual.grad_weight[6], 0.0F);
    for (size_t c = 5; c < actual.grad_bias.size(); ++c) { EXPECT_FLOAT_EQ(actual.grad_bias[c], 0.0F); }
}

TEST_F(IluvatarLayerNormTest, EmptyTokensReturnZeroAffineGradients) {
    for (const auto &dims : {std::vector<int64_t>{0, 3, 5}, std::vector<int64_t>{2, 0, 5}}) {
        const auto data = MakeCase(dims[0], dims[1], dims[2], 1, 2);
        const auto actual = RunLayerNorm(device_, data);
        ExpectResultsNear(actual, RunLayerNorm(Device(), data));
        EXPECT_TRUE(actual.output.empty());
        EXPECT_TRUE(actual.mean.empty());
        EXPECT_TRUE(actual.rstd.empty());
        EXPECT_TRUE(actual.grad_input.empty());
        ExpectNear(actual.grad_weight, std::vector<float>(6, 0.0F), "empty dweight");
        ExpectNear(actual.grad_bias, std::vector<float>(7, 0.0F), "empty dbias");
    }
}

} // namespace
