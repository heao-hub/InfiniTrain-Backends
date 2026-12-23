#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>

#include <glog/logging.h>
#include <gtest/gtest.h>

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/tensor.h"

namespace {

using infini_train::BF16;
using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
using infini_train::core::GetDeviceGuardImpl;
using Dims = std::vector<int64_t>;
using Values = std::vector<float>;
using Tensors = std::vector<std::shared_ptr<Tensor>>;
using Graph = std::function<std::shared_ptr<Tensor>(const Tensors &)>;
constexpr auto kFp32 = DataType::kFLOAT32;
constexpr auto kBf16 = DataType::kBFLOAT16;

struct Input {
    Dims dims;
    Values values;
};

struct Result {
    Values output;
    std::vector<Values> grads;
};

size_t Count(const Dims &dims) {
    return std::accumulate(dims.begin(), dims.end(), size_t{1}, std::multiplies<size_t>());
}

Input Pattern(const Dims &dims, int seed = 0) {
    Input data{dims, Values(Count(dims))};
    for (size_t i = 0; i < data.values.size(); ++i) {
        data.values[i] = static_cast<float>(static_cast<int>((i * 7 + seed) % 23) - 11) * 0.125F;
    }
    return data;
}

std::shared_ptr<Tensor> MakeTensor(const Input &input, Device device, DataType dtype) {
    CHECK_EQ(Count(input.dims), input.values.size());
    if (input.values.empty()) {
        return std::make_shared<Tensor>(input.dims, dtype, device);
    }
    auto fp32 = std::make_shared<Tensor>(input.values.data(), input.dims, kFp32, device);
    return dtype == kFp32 ? fp32 : std::make_shared<Tensor>(fp32->To(dtype));
}

Values Read(const std::shared_ptr<Tensor> &tensor, const Dims &dims, Device device, DataType dtype) {
    CHECK(tensor);
    EXPECT_EQ(tensor->Dims(), dims);
    EXPECT_EQ(tensor->Dtype(), dtype);
    EXPECT_EQ(tensor->GetDevice(), device);
    EXPECT_EQ(tensor->NumElements(), Count(dims));
    if (tensor->NumElements() == 0) {
        return {};
    }
    Tensor host = tensor->To(Device());
    if (!device.IsCPU()) {
        GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    }
    Values result(host.NumElements());
    if (host.Dtype() == kBf16) {
        const auto *p = static_cast<const BF16 *>(host.DataPtr());
        std::transform(p, p + result.size(), result.begin(), [](BF16 v) { return static_cast<float>(v); });
    } else {
        CHECK(host.Dtype() == kFp32);
        std::copy_n(static_cast<const float *>(host.DataPtr()), result.size(), result.begin());
    }
    return result;
}

Result RunGraph(Device device, const Graph &graph, const std::vector<Input> &inputs, const Input &upstream,
                DataType dtype = kFp32) {
    const infini_train::AutocastGuard guard(infini_train::AutocastContext{});
    Tensors x;
    for (const auto &data : inputs) { x.push_back(MakeTensor(data, device, dtype)->RequiresGrad()); }
    const auto output = graph(x);
    auto dy = MakeTensor(upstream, device, dtype);
    output->Backward(dy);
    Result result{Read(output, upstream.dims, device, dtype), {}};
    for (size_t i = 0; i < inputs.size(); ++i) {
        result.grads.push_back(Read(x[i]->grad(), inputs[i].dims, device, dtype));
    }
    return result;
}

void ExpectValues(const Values &actual, const Values &expected, const char *name) {
    ASSERT_EQ(actual.size(), expected.size());
    double max_abs = 0.0;
    double max_scaled = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        ASSERT_TRUE(std::isfinite(actual[i]) && std::isfinite(expected[i])) << name << " element=" << i;
        const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
        const double scaled = error / (2e-6 + 2e-5 * std::abs(expected[i]));
        max_abs = std::max(max_abs, error);
        if (scaled > max_scaled) {
            max_scaled = scaled;
            worst = i;
        }
    }
    std::cout << "[Elementwise] " << name << " max_abs=" << max_abs << '\n';
    if (max_scaled > 1.0) {
        ADD_FAILURE() << name << " element=" << worst << " actual=" << actual[worst] << " expected=" << expected[worst]
                      << " error_over_tolerance=" << max_scaled;
    }
}

void ExpectResult(const Result &actual, const Result &expected) {
    ExpectValues(actual.output, expected.output, "output");
    ASSERT_EQ(actual.grads.size(), expected.grads.size());
    for (size_t i = 0; i < actual.grads.size(); ++i) {
        SCOPED_TRACE(i);
        ExpectValues(actual.grads[i], expected.grads[i], "gradient");
    }
}

class IluvatarElementwiseTest : public testing::Test {
protected:
    const Device device_{Device::DeviceType::kPrivateUse1, 0};

    void SetUp() override {
        auto *impl = GetDeviceGuardImpl(device_.type());
        ASSERT_NE(impl, nullptr);
        ASSERT_GT(impl->DeviceCount(), 0);
    }

    void CompareCpu(const Graph &graph, const std::vector<Input> &inputs, const Input &dy) const {
        const auto expected = RunGraph(Device(), graph, inputs, dy);
        ExpectResult(RunGraph(device_, graph, inputs, dy), expected);
    }
};

TEST_F(IluvatarElementwiseTest, UnaryFunctionsAndBothPowerDirections) {
    const Input signed_x{{2, 3}, {-2, -0.5F, 0, 0.25F, 1, 2.5F}};
    const Input positive_x{{2, 3}, {0.25F, 0.5F, 1, 1.25F, 2, 4}};
    const auto dy = Pattern({2, 3}, 2);
    CompareCpu([](const Tensors &x) { return x[0]->Neg(); }, {signed_x}, dy);
    CompareCpu([](const Tensors &x) { return x[0]->Sin(); }, {signed_x}, dy);
    CompareCpu([](const Tensors &x) { return x[0]->Cos(); }, {signed_x}, dy);
    CompareCpu([](const Tensors &x) { return x[0]->Exp(); }, {signed_x}, dy);
    CompareCpu([](const Tensors &x) { return x[0]->Tanh(); }, {signed_x}, dy);
    CompareCpu([](const Tensors &x) { return x[0]->Pow(3.0F); }, {signed_x}, dy);
    CompareCpu([](const Tensors &x) { return x[0]->Pow(0.5F); }, {positive_x}, dy);
    CompareCpu([](const Tensors &x) { return infini_train::nn::function::Pow(2.0F, x[0]); }, {signed_x}, dy);
    CompareCpu([](const Tensors &x) { return x[0]->Reciprocal(); }, {positive_x}, dy);
    CompareCpu([](const Tensors &x) { return x[0]->Log(); }, {positive_x}, dy);
    CompareCpu([](const Tensors &x) { return x[0]->Rsqrt(); }, {positive_x}, dy);
}

TEST_F(IluvatarElementwiseTest, ScalingAndScalarLoss) {
    CompareCpu([](const Tensors &x) { return (x[0] + 0.25F) * -1.5F; }, {Pattern({2, 257})}, Pattern({2, 257}, 4));
    const auto actual = RunGraph(device_, [](const Tensors &x) { return x[0] / 4.0F; }, {{{}, {2.0F}}}, {{}, {-2.0F}});
    ExpectResult(actual, {{0.5F}, {{-0.5F}}});
}

TEST_F(IluvatarElementwiseTest, DenseBinaryForwardAndBothGradients) {
    const std::vector<Input> data{Pattern({2, 3}), {{2, 3}, {0.25F, -1, 0.5F, 3, -2, 1.5F}}};
    const auto dy = Pattern({2, 3}, 8);
    CompareCpu([](const Tensors &x) { return x[0] + x[1]; }, data, dy);
    CompareCpu([](const Tensors &x) { return x[0] - x[1]; }, data, dy);
    CompareCpu([](const Tensors &x) { return x[0] * x[1]; }, data, dy);
    CompareCpu([](const Tensors &x) { return x[0] / x[1]; }, data, dy);
}

TEST_F(IluvatarElementwiseTest, AddGradientsDoNotAlias) {
    const auto data = Pattern({2, 3});
    auto a = MakeTensor(data, device_, kFp32)->RequiresGrad();
    auto b = MakeTensor(data, device_, kFp32)->RequiresGrad();
    auto dy = MakeTensor(data, device_, kFp32);
    (a + b)->Backward(dy);
    ASSERT_NE(a->grad(), nullptr);
    ASSERT_NE(b->grad(), nullptr);
    EXPECT_NE(a->grad()->DataPtr(), b->grad()->DataPtr());
    EXPECT_NE(a->grad()->DataPtr(), dy->DataPtr());
    EXPECT_NE(b->grad()->DataPtr(), dy->DataPtr());
    a->grad()->Fill(0.0F);
    ExpectValues(Read(b->grad(), data.dims, device_, kFp32), data.values, "unchanged sibling");
}

TEST_F(IluvatarElementwiseTest, PositionEmbeddingAndChannelBias) {
    const auto tokens = Pattern({2, 3, 5});
    const auto position = Pattern({3, 5}, 3);
    const auto bias = Pattern({5}, 4);
    const auto dy = Pattern(tokens.dims, 6);
    CompareCpu([](const Tensors &x) { return x[0] + x[1] + x[2]; }, {tokens, position, bias}, dy);
    CompareCpu([](const Tensors &x) { return x[0] - x[1]; }, {tokens, bias}, dy);
    CompareCpu([](const Tensors &x) { return x[0] + x[1]; }, {Pattern({2, 33, 5}), bias}, Pattern({2, 33, 5}, 8));
}

TEST_F(IluvatarElementwiseTest, BroadcastInteriorAndMultipleAxes) {
    const auto x = Pattern({2, 3, 5, 7});
    const auto dy = Pattern(x.dims, 3);
    CompareCpu([](const Tensors &v) { return v[0] * v[1]; }, {x, Pattern({1, 3, 1, 7}, 4)}, dy);
    CompareCpu([](const Tensors &v) { return v[0] / v[1]; }, {x, {{3, 1, 1}, {0.5F, -2.0F, 4.0F}}}, dy);
}

TEST_F(IluvatarElementwiseTest, MultiplicationReductionTails) {
    for (const int64_t width : {31, 33, 63, 64, 257, 1025}) {
        SCOPED_TRACE(width);
        CompareCpu([](const Tensors &x) { return x[0] * x[1]; }, {Pattern({3, width}), Pattern({3, 1}, 4)},
                   Pattern({3, width}, 2));
    }
}

TEST_F(IluvatarElementwiseTest, RankZeroTensorBroadcast) {
    const auto data = Pattern({2, 3});
    const auto dy = Pattern(data.dims, 5);
    const Input scalar{{}, {2.0F}};
    CompareCpu([](const Tensors &x) { return x[0] * x[1]; }, {data, scalar}, dy);
    const auto actual = RunGraph(
        device_, [](const Tensors &x) { return x[0] - x[1]; }, {scalar, data}, dy);
    Values y, dx;
    float ds = 0;
    for (size_t i = 0; i < data.values.size(); ++i) {
        y.push_back(2.0F - data.values[i]);
        dx.push_back(-dy.values[i]);
        ds += dy.values[i];
    }
    ExpectResult(actual, {y, {{ds}, dx}});
}

TEST_F(IluvatarElementwiseTest, BothOperandsBroadcastWithIndependentGradients) {
    // The pinned CPU binary kernel can only broadcast its right argument.
    const Input a{{2, 1, 2}, {-2, 1.5F, 3, -0.5F}};
    const Input b{{1, 3, 1}, {0.5F, -2, 4}};
    const Input dy = Pattern({2, 3, 2}, 2);
    Result expected{Values(12), {Values(4), Values(3)}};
    for (size_t batch = 0; batch < 2; ++batch) {
        for (size_t row = 0; row < 3; ++row) {
            for (size_t col = 0; col < 2; ++col) {
                const size_t i = (batch * 3 + row) * 2 + col;
                const size_t j = batch * 2 + col;
                const float denominator = b.values[row];
                expected.output[i] = a.values[j] / denominator;
                expected.grads[0][j] += dy.values[i] / denominator;
                expected.grads[1][row] -= dy.values[i] * a.values[j] / (denominator * denominator);
            }
        }
    }
    ExpectResult(RunGraph(
                     device_, [](const Tensors &x) { return x[0] / x[1]; }, {a, b}, dy),
                 expected);
}

TEST_F(IluvatarElementwiseTest, EmptyOutputGivesZeroBroadcastGradient) {
    const Input empty{{2, 0, 4}, {}};
    const Input bias = Pattern({4});
    const auto result = RunGraph(
        device_, [](const Tensors &x) { return (x[0] + x[1])->Tanh(); }, {empty, bias}, empty);
    ExpectResult(result, {{}, {{}, Values(4, 0.0F)}});
    GetDeviceGuardImpl(device_.type())->SynchronizeDevice(device_);
}

TEST_F(IluvatarElementwiseTest, ComparisonsAndLogicalMasks) {
    const Input a{{2, 3}, {-2, 0, 2, 0, 1, -1}};
    const Input b{{3}, {-2, 0, 1}};
    const std::vector<Graph> operations{
        [](const Tensors &x) { return x[0]->Equals(x[1]); }, [](const Tensors &x) { return x[0]->Lt(x[1]); },
        [](const Tensors &x) { return x[0]->Le(x[1]); },     [](const Tensors &x) { return x[0]->Gt(x[1]); },
        [](const Tensors &x) { return x[0]->Ge(x[1]); },     [](const Tensors &x) { return x[0]->And(x[1]); },
        [](const Tensors &x) { return x[0]->Or(x[1]); },     [](const Tensors &x) { return x[0]->Equals(0.0F); },
        [](const Tensors &x) { return x[0]->Lt(0.0F); },     [](const Tensors &x) { return x[0]->Le(0.0F); },
        [](const Tensors &x) { return x[0]->Gt(0.0F); },     [](const Tensors &x) { return x[0]->Ge(0.0F); },
    };
    const auto run_mask = [&](Device device, const Graph &fn) {
        const Tensors x{MakeTensor(a, device, kFp32), MakeTensor(b, device, kFp32)};
        return Read(fn(x), a.dims, device, kFp32);
    };
    for (size_t i = 0; i < operations.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_EQ(run_mask(device_, operations[i]), run_mask(Device(), operations[i]));
    }
}

TEST_F(IluvatarElementwiseTest, ReusedInputAccumulatesAllBranches) {
    const auto x = Pattern({2, 3, 5});
    const auto dy = Pattern(x.dims, 3);
    const auto actual = RunGraph(
        device_, [](const Tensors &v) { return v[0] * v[0] + v[0]; }, {x}, dy);
    Values y, dx;
    for (size_t i = 0; i < x.values.size(); ++i) {
        const float value = x.values[i];
        y.push_back(value * value + value);
        dx.push_back(dy.values[i] * (2.0F * value + 1.0F));
    }
    ExpectResult(actual, {y, {dx}});
}

TEST_F(IluvatarElementwiseTest, NewGeluMatchesCpuAndDoubleFiniteDifferences) {
    const Input x{{2, 4}, {-3, -1.25F, -0.5F, 0, 0.25F, 0.75F, 1.25F, 2.5F}};
    const Input dy = Pattern(x.dims, 3);
    const Graph gelu = [](const Tensors &v) { return infini_train::nn::NewGELU().Forward(v)[0]; };
    const auto actual = RunGraph(device_, gelu, {x}, dy);
    ExpectResult(actual, RunGraph(Device(), gelu, {x}, dy));

    const auto reference = [](double t) {
        return 0.5 * t * (1.0 + std::tanh(std::sqrt(2.0 / std::acos(-1.0)) * (t + 0.044715 * t * t * t)));
    };
    constexpr double h = 1e-4;
    Values y, dx;
    for (size_t i = 0; i < x.values.size(); ++i) {
        const double t = x.values[i];
        y.push_back(static_cast<float>(reference(t)));
        dx.push_back(static_cast<float>(dy.values[i] * (reference(t + h) - reference(t - h)) / (2 * h)));
    }
    ExpectResult(actual, {y, {dx}});
}

TEST_F(IluvatarElementwiseTest, ResidualBiasAndScaledCrossEntropy) {
    const auto graph = [](const Tensors &x) {
        auto hidden = x[0] + x[1];
        auto logits = x[0] + infini_train::nn::NewGELU().Forward({hidden})[0];
        auto labels = std::make_shared<Tensor>(std::vector<int64_t>{2, 3}, DataType::kINT64, logits->GetDevice());
        labels->Fill(1);
        auto loss = std::make_shared<infini_train::autograd::CrossEntropy>()->Apply({logits, labels})[0];
        return loss / 4.0F;
    };
    CompareCpu(graph, {Pattern({2, 3, 5}), Pattern({5}, 3)}, {{}, {1.0F}});
}

TEST_F(IluvatarElementwiseTest, ScaledAttentionScoresWithSoftmax) {
    const Dims dims{2, 3, 5, 5};
    const auto graph
        = [](const Tensors &x) { return infini_train::nn::function::Softmax(x[0] * (1.0F / std::sqrt(8.0F)), -1); };
    CompareCpu(graph, {Pattern(dims)}, Pattern(dims, 3));
}

TEST_F(IluvatarElementwiseTest, BFloat16BroadcastAccumulatesInFloat) {
    // All operands are exactly representable. Round once after the reduction.
    const Input x = Pattern({2, 257}, 1);
    const Input scale{{2, 1}, {-0.5F, 1.5F}};
    const Input dy = Pattern(x.dims, 7);
    const Graph product = [](const Tensors &v) { return v[0] * v[1]; };
    auto expected = RunGraph(Device(), product, {x, scale}, dy);
    const auto round_bf16 = [](Values &values) {
        for (auto &value : values) { value = static_cast<float>(BF16(value)); }
    };
    round_bf16(expected.output);
    for (auto &grad : expected.grads) { round_bf16(grad); }
    ExpectResult(RunGraph(device_, product, {x, scale}, dy, kBf16), expected);
}

} // namespace
