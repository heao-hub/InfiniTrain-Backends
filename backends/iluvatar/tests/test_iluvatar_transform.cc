#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include <glog/logging.h>
#include <gtest/gtest.h>

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/transform.h"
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
namespace fn = infini_train::nn::function;

constexpr auto kFp32 = DataType::kFLOAT32;
constexpr auto kBf16 = DataType::kBFLOAT16;

size_t Count(const std::vector<int64_t> &dims) {
    return std::accumulate(dims.begin(), dims.end(), size_t{1}, std::multiplies<size_t>());
}

std::vector<float> Pattern(const std::vector<int64_t> &dims, int seed) {
    std::vector<float> values(Count(dims));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(static_cast<int>((i * 17 + seed) % 251) - 125) / 64.0f;
    }
    return values;
}

void Sync(Device device) {
    if (!device.IsCPU()) {
        GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    }
}

std::shared_ptr<Tensor> Make(Device device, const std::vector<int64_t> &dims, const std::vector<float> &values,
                             DataType dtype = kFp32) {
    CHECK_EQ(values.size(), Count(dims));
    if (values.empty()) {
        return std::make_shared<Tensor>(dims, dtype, device);
    }
    auto fp32 = std::make_shared<Tensor>(values.data(), dims, kFp32, device);
    Sync(device); // The caller may have supplied a temporary host vector.
    return dtype == kFp32 ? fp32 : std::make_shared<Tensor>(fp32->To(dtype));
}

std::vector<float> Read(const std::shared_ptr<Tensor> &tensor, Device device, const std::vector<int64_t> &dims,
                        DataType dtype = kFp32) {
    CHECK(tensor);
    EXPECT_EQ(tensor->GetDevice(), device);
    EXPECT_EQ(tensor->Dims(), dims);
    EXPECT_EQ(tensor->Dtype(), dtype);
    CHECK_EQ(tensor->NumElements(), Count(dims));
    std::vector<float> result(tensor->NumElements());
    if (!result.empty()) {
        auto host = tensor->To(Device());
        Sync(device);
        if (host.Dtype() == kBf16) {
            const auto *data = static_cast<const BF16 *>(host.DataPtr());
            std::transform(data, data + result.size(), result.begin(), [](BF16 x) { return static_cast<float>(x); });
        } else {
            CHECK(host.Dtype() == kFp32);
            std::copy_n(static_cast<const float *>(host.DataPtr()), result.size(), result.begin());
        }
    }
    return result;
}

struct Result {
    std::vector<float> output;
    std::vector<std::vector<float>> gradients;
};

template <typename Graph>
Result RunGraph(Device device, const std::vector<std::vector<int64_t>> &shapes, const std::vector<int64_t> &output_dims,
           const Graph &graph) {
    std::vector<std::shared_ptr<Tensor>> inputs;
    for (size_t i = 0; i < shapes.size(); ++i) {
        inputs.push_back(Make(device, shapes[i], Pattern(shapes[i], 31 * i))->RequiresGrad());
    }
    auto output = graph(inputs);
    auto dy = Make(device, output_dims, Pattern(output_dims, 71));
    output->Backward(dy);
    Result result{Read(output, device, output_dims), {}};
    for (size_t i = 0; i < inputs.size(); ++i) {
        result.gradients.push_back(Read(inputs[i]->grad(), device, shapes[i]));
    }
    return result;
}

class IluvatarTransformTest : public testing::Test {
protected:
    const Device device_{Device::DeviceType::kPrivateUse1, 0};
    const infini_train::AutocastGuard guard_{infini_train::AutocastContext{}};

    void SetUp() override {
        auto *impl = GetDeviceGuardImpl(device_.type());
        ASSERT_NE(impl, nullptr);
        ASSERT_GT(impl->DeviceCount(), 0);
    }

    template <typename Graph>
    void CompareCpu(const std::vector<std::vector<int64_t>> &shapes, const std::vector<int64_t> &output_dims,
                    const Graph &graph) const {
        const auto expected = RunGraph(Device(), shapes, output_dims, graph);
        const auto actual = RunGraph(device_, shapes, output_dims, graph);
        EXPECT_EQ(actual.output, expected.output);
        EXPECT_EQ(actual.gradients, expected.gradients);
    }
};

TEST_F(IluvatarTransformTest, SliceMultipleAxesAndNonDivisibleSteps) {
    CompareCpu({{3, 7, 11}}, {2, 3, 4}, [](const auto &x) {
        return x[0]->Slice({1, 0, 1}, {3, 7, 11}, {1, 3, 3});
    });
    CompareCpu({{2, 4, 8}}, {2, 4, 4}, [](const auto &x) { return x[0]->Slice(-1, 1, 8, 2); });
}

TEST_F(IluvatarTransformTest, EmptySliceZerosEntireInputGradient) {
    auto input = Make(device_, {2, 3, 4}, Pattern({2, 3, 4}, 0))->RequiresGrad();
    auto output = input->Slice(1, 2, 2);
    output->Backward(Make(device_, {2, 0, 4}, {}));
    EXPECT_TRUE(Read(output, device_, {2, 0, 4}).empty());
    EXPECT_EQ(Read(input->grad(), device_, {2, 3, 4}), std::vector<float>(24, 0.0f));
}

TEST_F(IluvatarTransformTest, SingletonSliceWithLargeStepAndManyUnitAxes) {
    std::vector<int64_t> dims(40, 1);
    dims[17] = 3;
    auto x = Make(device_, dims, {10, 20, 30})->RequiresGrad();
    auto y = x->Slice(17, 1, 3, std::numeric_limits<int64_t>::max());
    auto sliced = dims;
    sliced[17] = 1;
    y->Backward(Make(device_, sliced, {-7}));
    EXPECT_EQ(Read(y, device_, sliced), std::vector<float>({20}));
    EXPECT_EQ(Read(x->grad(), device_, dims), std::vector<float>({0, -7, 0}));
}

TEST_F(IluvatarTransformTest, QkvSlicesAccumulateThreeBranches) {
    CompareCpu({{2, 5, 24}}, {2, 2, 5, 4}, [](const auto &x) {
        auto heads = [&](int start) {
            return x[0]->Slice(-1, start, start + 8)->View({2, 5, 2, 4})->Transpose(1, 2);
        };
        return heads(0) + heads(8) * 2.0f + heads(16) * 4.0f;
    });
}

TEST_F(IluvatarTransformTest, TransposeNegativeNonAdjacentAndSameAxes) {
    CompareCpu({{2, 3, 5, 7}}, {2, 3, 7, 5}, [](const auto &x) { return x[0]->Transpose(-2, -1); });
    CompareCpu({{3, 1, 257}}, {257, 1, 3}, [](const auto &x) { return x[0]->Transpose(0, 2); });
    CompareCpu({{4, 5}}, {4, 5}, [](const auto &x) { return x[0]->Transpose(0, 0); });
}

TEST_F(IluvatarTransformTest, RectangularUpperAndLowerWithOffsets) {
    for (int diagonal : {-5, -1, 0, 1, 6}) {
        SCOPED_TRACE(diagonal);
        CompareCpu({{3, 5}}, {3, 5}, [=](const auto &x) { return fn::Tril(x[0], diagonal); });
        CompareCpu({{3, 5}}, {3, 5}, [=](const auto &x) { return fn::Triu(x[0], diagonal); });
    }
}

TEST_F(IluvatarTransformTest, BatchedTriangleRestartsRowNumbers) {
    auto x = Make(device_, {2, 2, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})->RequiresGrad();
    auto y = fn::Tril(x, -1);
    y->Backward(Make(device_, {2, 2, 3}, std::vector<float>(12, 3.0f)));
    EXPECT_EQ(Read(y, device_, {2, 2, 3}), std::vector<float>({0, 0, 0, 4, 0, 0, 0, 0, 0, 10, 0, 0}));
    EXPECT_EQ(Read(x->grad(), device_, {2, 2, 3}), std::vector<float>({0, 0, 0, 3, 0, 0, 0, 0, 0, 3, 0, 0}));
}

TEST_F(IluvatarTransformTest, BooleanMaskPrefersTrailingAxisWhenAmbiguous) {
    auto mask = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kBOOL, Device());
    auto *data = static_cast<bool *>(mask->DataPtr());
    data[0] = true;
    data[1] = false;
    auto x = Make(device_, {2, 2}, {1, 2, 3, 4})->RequiresGrad();
    auto y = x->MaskedFill(std::make_shared<Tensor>(mask->To(device_)), -2);
    y->Backward(Make(device_, {2, 2}, {5, 6, 7, 8}));
    EXPECT_EQ(Read(y, device_, {2, 2}), std::vector<float>({-2, 2, -2, 4}));
    EXPECT_EQ(Read(x->grad(), device_, {2, 2}), std::vector<float>({0, 6, 0, 8}));
}

TEST_F(IluvatarTransformTest, MaskLeadingAndInteriorAxes) {
    const auto values = Pattern({2, 3, 4}, 1);
    const auto dy = Pattern({2, 3, 4}, 3);
    for (const std::vector<int64_t> &shape : std::vector<std::vector<int64_t>>{{2, 3}, {1, 3, 1}}) {
        std::vector<float> mask(Count(shape), 0.0f);
        mask[1] = 1.0f;
        auto x = Make(device_, {2, 3, 4}, values)->RequiresGrad();
        auto y = x->MaskedFill(Make(device_, shape, mask), -17.0f);
        y->Backward(Make(device_, {2, 3, 4}, dy));
        auto result = Read(y, device_, {2, 3, 4});
        auto dx = Read(x->grad(), device_, {2, 3, 4});
        for (size_t i = 0; i < values.size(); ++i) {
            const bool masked = shape.size() == 2 ? i / 4 == 1 : i / 4 % 3 == 1;
            EXPECT_EQ(result[i], masked ? -17.0f : values[i]);
            EXPECT_EQ(dx[i], masked ? 0.0f : dy[i]);
        }
    }
}

TEST_F(IluvatarTransformTest, CausalMaskAndSoftmax) {
    const auto graph = [](const auto &inputs) {
        auto ones = Make(inputs[0]->GetDevice(), {5, 5}, std::vector<float>(25, 1.0f));
        auto mask = fn::Triu(ones, 1)->View({1, 1, 5, 5});
        return fn::Softmax(inputs[0]->MaskedFill(mask, -std::numeric_limits<float>::infinity()), -1);
    };
    const auto cpu = RunGraph(Device(), {{2, 3, 5, 5}}, {2, 3, 5, 5}, graph);
    const auto gpu = RunGraph(device_, {{2, 3, 5, 5}}, {2, 3, 5, 5}, graph);
    for (size_t i = 0; i < cpu.output.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_NEAR(gpu.output[i], cpu.output[i], 2e-6f + 2e-5f * std::abs(cpu.output[i]));
        EXPECT_NEAR(gpu.gradients[0][i], cpu.gradients[0][i], 2e-6f + 2e-5f * std::abs(cpu.gradients[0][i]));
        if (i % 5 > (i / 5) % 5) {
            EXPECT_EQ(gpu.output[i], 0.0f);
            EXPECT_EQ(gpu.gradients[0][i], 0.0f);
        }
    }
}

TEST_F(IluvatarTransformTest, RepeatHeadsAndSumNonuniformGradients) {
    CompareCpu({{2, 5, 3, 4}}, {2, 5, 12, 4}, [](const auto &x) { return x[0]->RepeatInterleave(4, -2); });
    CompareCpu({{3, 5}}, {3, 15}, [](const auto &x) { return x[0]->RepeatInterleave(3, 1); });
    CompareCpu({{2, 3}}, {2, 3}, [](const auto &x) { return x[0]->RepeatInterleave(1, 0); });
}

TEST_F(IluvatarTransformTest, RepeatBFloat16AccumulatesInFloat) {
    auto x = Make(device_, {1, 2}, {1.5f, -3.0f}, kBf16)->RequiresGrad();
    auto y = x->RepeatInterleave(3, 0);
    y->Backward(Make(device_, {3, 2}, {256, -256, 1, -1, -256, 256}, kBf16));
    EXPECT_EQ(Read(y, device_, {3, 2}, kBf16), std::vector<float>({1.5f, -3, 1.5f, -3, 1.5f, -3}));
    EXPECT_EQ(Read(x->grad(), device_, {1, 2}, kBf16), std::vector<float>({1, -1}));
}

TEST_F(IluvatarTransformTest, SplitTailAndReorderedConcat) {
    CompareCpu({{2, 7, 5}}, {2, 7, 5}, [](const auto &x) {
        auto parts = x[0]->Split(3, -2);
        CHECK_EQ(parts.size(), 3U);
        CHECK_EQ(parts[2]->Dims()[1], 1);
        return fn::Concat({parts[2], parts[0], parts[1]}, 1);
    });
}

TEST_F(IluvatarTransformTest, SplitBackwardChecksEveryPieceIndependently) {
    auto op = std::make_shared<infini_train::autograd::Split>(2, 1);
    auto x = Make(device_, {2, 3}, {1, 2, 3, 4, 5, 6})->RequiresGrad();
    auto parts = op->Apply({x});
    ASSERT_EQ(parts.size(), 2U);
    EXPECT_EQ(Read(parts[0], device_, {2, 2}), std::vector<float>({1, 2, 4, 5}));
    EXPECT_EQ(Read(parts[1], device_, {2, 1}), std::vector<float>({3, 6}));
    auto dx = op->Backward({Make(device_, {2, 2}, {7, 8, 9, 10}), Make(device_, {2, 1}, {-1, -2})});
    ASSERT_EQ(dx.size(), 1U);
    EXPECT_EQ(Read(dx[0], device_, {2, 3}), std::vector<float>({7, 8, -1, 9, 10, -2}));
}

TEST_F(IluvatarTransformTest, StackInsertsFirstMiddleAndLastAxes) {
    CompareCpu({{3, 5}, {3, 5}}, {2, 3, 5}, [](const auto &x) { return fn::Stack(x, 0); });
    CompareCpu({{3, 5}, {3, 5}, {3, 5}}, {3, 3, 5}, [](const auto &x) { return fn::Stack(x, 1); });
    CompareCpu({{3, 5}, {3, 5}}, {3, 5, 2}, [](const auto &x) { return fn::Stack(x, -1); });
    CompareCpu({{}, {}}, {2}, [](const auto &x) { return fn::Stack(x, 0); });
}

TEST_F(IluvatarTransformTest, ConcatUnequalWidthsAndNegativeAxis) {
    CompareCpu({{2, 1, 3}, {2, 4, 3}, {2, 2, 3}}, {2, 7, 3}, [](const auto &x) { return fn::Concat(x, -2); });
    CompareCpu({{1, 2}, {3, 2}}, {4, 2}, [](const auto &x) { return fn::Concat(x, 0); });
}

TEST_F(IluvatarTransformTest, ConcatEmptyMiddleAndBackward) {
    auto a = Make(device_, {2, 1}, {1, 2})->RequiresGrad();
    auto b = Make(device_, {2, 0}, {})->RequiresGrad();
    auto c = Make(device_, {2, 2}, {3, 4, 5, 6})->RequiresGrad();
    auto y = fn::Concat({a, b, c}, -1);
    y->Backward(Make(device_, {2, 3}, {10, 11, 12, 13, 14, 15}));
    EXPECT_EQ(Read(y, device_, {2, 3}), std::vector<float>({1, 3, 4, 2, 5, 6}));
    EXPECT_EQ(Read(a->grad(), device_, {2, 1}), std::vector<float>({10, 13}));
    EXPECT_TRUE(Read(b->grad(), device_, {2, 0}).empty());
    EXPECT_EQ(Read(c->grad(), device_, {2, 2}), std::vector<float>({11, 12, 14, 15}));
}

TEST_F(IluvatarTransformTest, EmptyRepeatTransposeAndMask) {
    auto input = Make(device_, {2, 0, 4}, {})->RequiresGrad();
    auto y = input->RepeatInterleave(3, 1)->Transpose(0, 2)->MaskedFill(Make(device_, {}, {1}), 7.0f);
    y->Backward(Make(device_, {4, 0, 2}, {}));
    EXPECT_TRUE(Read(y, device_, {4, 0, 2}).empty());
    EXPECT_TRUE(Read(input->grad(), device_, {2, 0, 4}).empty());
    Sync(device_);
}

TEST_F(IluvatarTransformTest, BFloat16SliceTransposeAndFloatMask) {
    auto x = Make(device_, {2, 3}, {1, 2, 3, 4, 5, 6}, kBf16)->RequiresGrad();
    auto y = x->Slice(1, 0, 3, 2)->Transpose(0, 1)->MaskedFill(Make(device_, {2}, {0, 1}), -3);
    y->Backward(Make(device_, {2, 2}, {10, 11, 12, 13}, kBf16));
    EXPECT_EQ(Read(y, device_, {2, 2}, kBf16), std::vector<float>({1, -3, 3, -3}));
    EXPECT_EQ(Read(x->grad(), device_, {2, 3}, kBf16), std::vector<float>({10, 0, 12, 0, 0, 0}));
}

TEST_F(IluvatarTransformTest, TokenIdsPreserveInt64Bits) {
    const int64_t large = (int64_t{1} << 54) + 3;
    const std::vector<int64_t> values{large, 12, -large, 33, 45, 57};
    auto host = std::make_shared<Tensor>(std::vector<int64_t>{2, 3}, DataType::kINT64, Device());
    std::copy(values.begin(), values.end(), static_cast<int64_t *>(host->DataPtr()));
    auto x = std::make_shared<Tensor>(host->To(device_));
    auto y = x->Slice(-1, 0, 3, 2)->Transpose(0, 1);
    ASSERT_EQ(y->Dims(), std::vector<int64_t>({2, 2}));
    ASSERT_EQ(y->Dtype(), DataType::kINT64);
    auto output = y->To(Device());
    Sync(device_);
    const auto *data = static_cast<const int64_t *>(output.DataPtr());
    EXPECT_EQ(std::vector<int64_t>(data, data + 4), std::vector<int64_t>({large, 33, -large, 57}));
}

} // namespace
