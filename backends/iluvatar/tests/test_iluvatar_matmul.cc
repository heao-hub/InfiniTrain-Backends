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
#include "infini_train/include/autograd/matmul.h"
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

std::vector<float> Pattern(const std::vector<int64_t> &dims, size_t seed) {
    std::vector<float> data(Count(dims));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>(static_cast<int>((17 * i + seed) % 67) - 33) / 32.0f;
    }
    return data;
}

void Sync(Device device) {
    if (!device.IsCPU()) {
        GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    }
}

std::shared_ptr<Tensor> Make(Device device, const std::vector<int64_t> &dims, const std::vector<float> &data,
                             DataType dtype = kFp32) {
    CHECK_EQ(data.size(), Count(dims));
    if (data.empty()) {
        return std::make_shared<Tensor>(dims, dtype, device);
    }
    auto tensor = std::make_shared<Tensor>(data.data(), dims, kFp32, device);
    Sync(device); // Keep the caller's host data alive until the H2D copy completes.
    return dtype == kFp32 ? tensor : std::make_shared<Tensor>(tensor->To(dtype));
}

std::vector<float> Read(const std::shared_ptr<Tensor> &tensor, Device device, const std::vector<int64_t> &dims,
                        DataType dtype = kFp32) {
    CHECK(tensor);
    EXPECT_EQ(tensor->GetDevice(), device);
    EXPECT_EQ(tensor->Dims(), dims);
    EXPECT_EQ(tensor->Dtype(), dtype);
    CHECK_EQ(tensor->NumElements(), Count(dims));
    std::vector<float> values(tensor->NumElements());
    if (values.empty()) {
        return values;
    }
    auto host = tensor->To(Device());
    Sync(device);
    if (host.Dtype() == kBf16) {
        const auto *p = static_cast<const BF16 *>(host.DataPtr());
        std::transform(p, p + values.size(), values.begin(), [](BF16 v) { return static_cast<float>(v); });
    } else {
        CHECK(host.Dtype() == kFp32);
        std::copy_n(static_cast<const float *>(host.DataPtr()), values.size(), values.begin());
    }
    return values;
}

void ExpectClose(const std::vector<float> &actual, const std::vector<float> &expected, const char *name) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 2e-6f + 2e-5f * std::abs(expected[i])) << name << " element=" << i;
    }
}

struct Result {
    std::vector<float> output;
    std::vector<float> grad_input;
    std::vector<float> grad_other;
};

Result RunProduct(Device device, const std::vector<int64_t> &x_dims, const std::vector<int64_t> &w_dims,
                  bool need_x = true, bool need_w = true, bool autocast = false) {
    auto y_dims = x_dims;
    y_dims.back() = w_dims.back();
    auto x = Make(device, x_dims, Pattern(x_dims, 5));
    auto w = Make(device, w_dims, Pattern(w_dims, 41));
    x->set_requires_grad(need_x);
    w->set_requires_grad(need_w);

    std::shared_ptr<Tensor> y;
    if (autocast) {
        const infini_train::AutocastGuard guard(device.type(), kBf16);
        y = x->Matmul(w);
    } else {
        y = x->Matmul(w);
    }
    const auto dtype = autocast ? kBf16 : kFp32;
    y->Backward(Make(device, y_dims, Pattern(y_dims, 19), dtype));
    Result result{Read(y, device, y_dims, dtype), {}, {}};
    if (need_x) {
        result.grad_input = Read(x->grad(), device, x_dims);
    } else {
        EXPECT_EQ(x->grad(), nullptr);
    }
    if (need_w) {
        result.grad_other = Read(w->grad(), device, w_dims);
    } else {
        EXPECT_EQ(w->grad(), nullptr);
    }
    return result;
}

void Compare(const Result &actual, const Result &expected) {
    ExpectClose(actual.output, expected.output, "output");
    ExpectClose(actual.grad_input, expected.grad_input, "grad_input");
    ExpectClose(actual.grad_other, expected.grad_other, "grad_other");
}

class IluvatarMatmulTest : public testing::Test {
protected:
    const Device device_{Device::DeviceType::kPrivateUse1, 0};
    const infini_train::AutocastGuard guard_{infini_train::AutocastContext{}};

    void SetUp() override {
        auto *impl = GetDeviceGuardImpl(device_.type());
        ASSERT_NE(impl, nullptr);
        ASSERT_GT(impl->DeviceCount(), 0);
    }

    void CompareCpu(const std::vector<int64_t> &x_dims, const std::vector<int64_t> &w_dims,
                    bool need_x = true, bool need_w = true) const {
        const auto cpu = RunProduct(Device(), x_dims, w_dims, need_x, need_w);
        Compare(RunProduct(device_, x_dims, w_dims, need_x, need_w), cpu);
    }
};

TEST_F(IluvatarMatmulTest, HandComputedProductAndBothGradients) {
    auto x = Make(device_, {2, 3}, {1, 2, 3, -2, 1, 0})->RequiresGrad();
    auto w = Make(device_, {3, 2}, {1, -1, 2, 0, -3, 4})->RequiresGrad();
    auto y = x->Matmul(w);
    y->Backward(Make(device_, {2, 2}, {2, -1, 3, 4}));
    EXPECT_EQ(Read(y, device_, {2, 2}), std::vector<float>({-4, 11, 0, 2}));
    EXPECT_EQ(Read(x->grad(), device_, {2, 3}), std::vector<float>({3, 4, -10, -1, 6, 7}));
    EXPECT_EQ(Read(w->grad(), device_, {3, 2}), std::vector<float>({-4, -9, 7, 2, 6, -3}));
}

TEST_F(IluvatarMatmulTest, RectangularAndSingletonBatchesMatchCpu) {
    CompareCpu({3, 7}, {7, 5});
    CompareCpu({1, 1, 3, 7}, {1, 1, 7, 5});
    CompareCpu({3, 1}, {1, 4});
}

TEST_F(IluvatarMatmulTest, StridedBatchesWithDistinctValuesMatchCpu) {
    CompareCpu({3, 7, 5}, {3, 5, 11});
    CompareCpu({2, 3, 5, 4}, {2, 3, 4, 5});
    CompareCpu({2, 1, 3, 5, 7}, {2, 1, 3, 7, 2});
    CompareCpu({2, 3, 257}, {2, 257, 5});
}

TEST_F(IluvatarMatmulTest, OnlyOneOperandNeedsGradient) {
    CompareCpu({2, 3, 4}, {2, 4, 5}, true, false);
    CompareCpu({2, 3, 4}, {2, 4, 5}, false, true);
}

TEST_F(IluvatarMatmulTest, SameTensorAccumulatesBothGradients) {
    const auto evaluate = [](Device device) {
        const std::vector<int64_t> shape{2, 3, 3};
        auto x = Make(device, shape, Pattern(shape, 4))->RequiresGrad();
        auto y = x->Matmul(x);
        y->Backward(Make(device, shape, Pattern(shape, 9)));
        return Read(x->grad(), device, shape);
    };
    ExpectClose(evaluate(device_), evaluate(Device()), "shared operand");
}

TEST_F(IluvatarMatmulTest, EmptyBatchAndZeroContractions) {
    // K=0 makes the output zero, M=0 makes dW zero, N=0 makes dX zero.
    const auto k = RunProduct(device_, {2, 3, 0}, {2, 0, 4});
    EXPECT_EQ(k.output, std::vector<float>(24, 0.0f));
    const auto m = RunProduct(device_, {2, 0, 3}, {2, 3, 4});
    EXPECT_EQ(m.grad_other, std::vector<float>(24, 0.0f));
    const auto n = RunProduct(device_, {2, 3, 4}, {2, 4, 0});
    EXPECT_EQ(n.grad_input, std::vector<float>(24, 0.0f));
    const auto empty = RunProduct(device_, {0, 3, 4}, {0, 4, 5});
    EXPECT_TRUE(empty.output.empty() && empty.grad_input.empty() && empty.grad_other.empty());
    Sync(device_);
}

TEST_F(IluvatarMatmulTest, BFloat16AutocastReturnsFloatGradientsToFp32Leaves) {
    const std::vector<int64_t> x_dims{2, 3, 5};
    const std::vector<int64_t> w_dims{2, 5, 4};
    auto expected = RunProduct(Device(), x_dims, w_dims);
    // Pattern values are exactly representable in BF16. Round only the forward result.
    for (float &v : expected.output) {
        v = static_cast<float>(BF16(v));
    }
    Compare(RunProduct(device_, x_dims, w_dims, true, true, true), expected);
}

TEST_F(IluvatarMatmulTest, FloatUpstreamIsConvertedToSavedBFloat16Precision) {
    auto x = Make(device_, {1, 2}, {1, 2})->RequiresGrad();
    auto w = Make(device_, {2, 2}, {3, -1, 4, 5})->RequiresGrad();
    auto op = std::make_shared<infini_train::autograd::Matmul>();
    std::shared_ptr<Tensor> y;
    {
        const infini_train::AutocastGuard guard(device_.type(), kBf16);
        y = op->Apply({x, w})[0];
    }
    EXPECT_EQ(Read(y, device_, {1, 2}, kBf16), std::vector<float>({11, 9}));
    // Call the Function boundary directly. Tensor::Backward checks dy.dtype == y.dtype.
    auto gradients = op->Backward({Make(device_, {1, 2}, {1.001f, -2.002f})});
    ASSERT_EQ(gradients.size(), 2U);
    EXPECT_EQ(Read(gradients[0], device_, {1, 2}), std::vector<float>({5, -6}));
    EXPECT_EQ(Read(gradients[1], device_, {2, 2}), std::vector<float>({1, -2, 2, -4}));
}

TEST_F(IluvatarMatmulTest, CausalAttentionFromPackedQkvMatchesCpu) {
    // B=2, T=5, H=2, D=4. Distinct T and D catch swapped strides in both products.
    const auto attention = [](Device device) {
        const std::vector<int64_t> packed{2, 5, 24};
        const std::vector<int64_t> merged{2, 5, 8};
        auto qkv = Make(device, packed, Pattern(packed, 11))->RequiresGrad();
        const auto heads = [&](int start) {
            return qkv->Slice(-1, start, start + 8)->View({2, 5, 2, 4})->Transpose(1, 2);
        };
        auto q = heads(0);
        auto k = heads(8);
        auto v = heads(16);
        auto scores = q->Matmul(k->Transpose(-2, -1)) * 0.5f;
        auto ones = Make(device, {5, 5}, std::vector<float>(25, 1.0f));
        auto mask = fn::Triu(ones, 1)->View({1, 1, 5, 5});
        auto masked = scores->MaskedFill(mask, -std::numeric_limits<float>::infinity());
        auto probabilities = fn::Softmax(masked, -1);
        auto y = probabilities->Matmul(v)->Transpose(1, 2)->Contiguous()->View(merged);
        y->Backward(Make(device, merged, Pattern(merged, 43)));
        return Result{Read(y, device, merged), Read(qkv->grad(), device, packed), {}};
    };
    const auto expected = attention(Device());
    const auto actual = attention(device_);
    ExpectClose(actual.output, expected.output, "attention");
    ExpectClose(actual.grad_input, expected.grad_input, "packed QKV gradient");
}

TEST_F(IluvatarMatmulTest, GroupedQueryScoresSumGradientsIntoSharedKeys) {
    // Each KV head supplies two query heads. RepeatKV is explicit in c90338c.
    const auto scores = [](Device device) {
        const std::vector<int64_t> q_dims{2, 4, 3, 5};
        const std::vector<int64_t> k_dims{2, 7, 2, 5};
        const std::vector<int64_t> y_dims{2, 4, 3, 7};
        auto q = Make(device, q_dims, Pattern(q_dims, 3))->RequiresGrad();
        auto k = Make(device, k_dims, Pattern(k_dims, 23))->RequiresGrad();
        auto expanded = k->View({2, 7, 2, 1, 5})->RepeatInterleave(2, 3)->View({2, 7, 4, 5});
        auto y = q->Matmul(expanded->Transpose(1, 2)->Transpose(-2, -1));
        y->Backward(Make(device, y_dims, Pattern(y_dims, 41)));
        return Result{Read(y, device, y_dims), Read(q->grad(), device, q_dims), Read(k->grad(), device, k_dims)};
    };
    Compare(scores(device_), scores(Device()));
}

} // namespace
