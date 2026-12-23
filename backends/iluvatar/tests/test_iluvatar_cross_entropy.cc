#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>

#include <glog/logging.h>
#include <gtest/gtest.h>

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace {

using infini_train::BF16;
using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
using infini_train::core::GetDeviceGuardImpl;

constexpr auto kFp32 = DataType::kFLOAT32;
constexpr auto kBf16 = DataType::kBFLOAT16;
enum class Mode { Fp32, Bf16, Autocast };

struct Example {
    std::vector<int64_t> dims;
    std::vector<float> logits;
    std::vector<int64_t> labels;
    DataType label_type = DataType::kINT64;
};

struct Result {
    float loss;
    std::vector<float> dx;
};

std::vector<float> ToHost(const std::shared_ptr<Tensor> &tensor) {
    const auto device = tensor->GetDevice();
    Tensor host = tensor->To(Device());
    if (device.type() != Device::DeviceType::kCPU) {
        GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    }
    if (host.Dtype() == kBf16) {
        const auto *p = static_cast<const BF16 *>(host.DataPtr());
        std::vector<float> values(host.NumElements());
        std::transform(p, p + values.size(), values.begin(), [](BF16 v) { return static_cast<float>(v); });
        return values;
    }
    CHECK(host.Dtype() == kFp32);
    const auto *p = static_cast<const float *>(host.DataPtr());
    return {p, p + host.NumElements()};
}

Result RunLoss(Device device, const Example &data, float upstream = 1.0F, Mode mode = Mode::Fp32, bool flat = false) {
    infini_train::AutocastContext context;
    context.enabled = mode == Mode::Autocast;
    context.device_type = device.type();
    context.autocast_dtype = kBf16;
    const infini_train::AutocastGuard guard(context);
    auto logits = std::make_shared<Tensor>(data.logits.data(), data.dims, kFp32, device);
    if (mode != Mode::Fp32) {
        logits = std::make_shared<Tensor>(logits->To(kBf16));
    }

    std::vector<int64_t> shape(data.dims.begin(), data.dims.end() - 1);
    if (flat) {
        shape = {static_cast<int64_t>(data.labels.size())};
    }
    auto host = std::make_shared<Tensor>(shape, data.label_type);
    CHECK_EQ(host->NumElements(), data.labels.size());
    if (data.label_type == DataType::kUINT8) {
        std::copy(data.labels.begin(), data.labels.end(), static_cast<uint8_t *>(host->DataPtr()));
    } else {
        std::copy(data.labels.begin(), data.labels.end(), static_cast<int64_t *>(host->DataPtr()));
    }
    auto target = std::make_shared<Tensor>(host->To(device));
    if (mode != Mode::Autocast) {
        logits->RequiresGrad();
    }
    auto fn = std::make_shared<infini_train::autograd::CrossEntropy>();
    auto loss = fn->Apply({logits, target})[0];
    const auto expected_type = mode == Mode::Bf16 ? kBf16 : kFp32;
    EXPECT_TRUE(loss->Dims().empty());
    EXPECT_EQ(loss->GetDevice(), device);
    EXPECT_EQ(loss->Dtype(), expected_type);

    std::shared_ptr<Tensor> dx;
    if (mode == Mode::Autocast) {
        // Check the FP32 function boundary. A BF16 leaf in c90338c cannot
        // accept a promoted FP32 gradient through Tensor::set_grad.
        auto grad = std::make_shared<Tensor>(&upstream, std::vector<int64_t>{}, kFp32, device);
        const auto grads = fn->Backward({grad});
        CHECK_EQ(grads.size(), 2U);
        EXPECT_EQ(grads[1], nullptr);
        dx = grads[0];
    } else {
        if (upstream == 1.0F) {
            loss->Backward();
        } else {
            auto grad = std::make_shared<Tensor>(&upstream, std::vector<int64_t>{}, kFp32, device);
            if (mode == Mode::Bf16) {
                grad = std::make_shared<Tensor>(grad->To(kBf16));
            }
            loss->Backward(grad);
        }
        dx = logits->grad();
    }
    CHECK(dx);
    EXPECT_EQ(target->grad(), nullptr);
    EXPECT_EQ(dx->Dtype(), expected_type);
    EXPECT_EQ(dx->Dims(), data.dims);
    EXPECT_EQ(dx->GetDevice(), device);
    return {ToHost(loss)[0], ToHost(dx)};
}

void ExpectClose(const Result &actual, const Result &expected) {
    ASSERT_EQ(actual.dx.size(), expected.dx.size());
    const auto tolerance = [](float ref) { return 2e-6F + 2e-5F * std::abs(ref); };
    ASSERT_TRUE(std::isfinite(actual.loss) && std::isfinite(expected.loss));
    EXPECT_NEAR(actual.loss, expected.loss, tolerance(expected.loss));
    float max_abs = 0.0F;
    float max_scaled = 0.0F;
    size_t worst = 0;
    for (size_t i = 0; i < expected.dx.size(); ++i) {
        ASSERT_TRUE(std::isfinite(actual.dx[i]) && std::isfinite(expected.dx[i])) << "dx[" << i << "]";
        const float error = std::abs(actual.dx[i] - expected.dx[i]);
        const float scaled = error / tolerance(expected.dx[i]);
        max_abs = std::max(max_abs, error);
        if (scaled > max_scaled) {
            max_scaled = scaled;
            worst = i;
        }
    }
    std::cout << "[CrossEntropy] loss=" << actual.loss << " loss_abs=" << std::abs(actual.loss - expected.loss)
              << " dx_max_abs=" << max_abs << '\n';
    if (max_scaled > 1.0F) {
        ADD_FAILURE() << "dx[" << worst << "] actual=" << actual.dx[worst] << " expected=" << expected.dx[worst]
                      << " error_over_tolerance=" << max_scaled;
    }
}

// Independent scalar objective for finite differences. No framework kernels
// or analytic softmax gradient are used in the reference.
double ReferenceLoss(const std::vector<double> &x, const std::vector<int64_t> &labels) {
    const size_t classes = x.size() / labels.size();
    double loss = 0.0;
    for (size_t r = 0; r < labels.size(); ++r) {
        const auto *row = x.data() + r * classes;
        const double maximum = *std::max_element(row, row + classes);
        double sum = 0.0;
        for (size_t c = 0; c < classes; ++c) { sum += std::exp(row[c] - maximum); }
        loss += std::log(sum) - (row[labels[r]] - maximum);
    }
    return loss / labels.size();
}

class IluvatarCrossEntropyTest : public testing::Test {
protected:
    const Device device_{Device::DeviceType::kPrivateUse1, 0};

    void SetUp() override {
        auto *impl = GetDeviceGuardImpl(device_.type());
        ASSERT_NE(impl, nullptr);
        ASSERT_GT(impl->DeviceCount(), 0);
    }
};

TEST_F(IluvatarCrossEntropyTest, Uint8TrainingExampleMatchesCpu) {
    const Example data{{2, 3}, {2, -1, 0.5F, -0.25F, 0.75F, 1.5F}, {0, 2}, DataType::kUINT8};
    const auto actual = RunLoss(device_, data);
    ExpectClose(actual, RunLoss(Device(), data));
    ExpectClose(actual,
                {0.36987238F, {-0.10720148F, 0.01955629F, 0.08764520F, 0.05278223F, 0.14347699F, -0.19625922F}});
}

TEST_F(IluvatarCrossEntropyTest, TokenLogitsWithNegativeUpstreamAndFlatLabels) {
    const Example data{{2, 2, 3}, {1, 2, 3, -1, 0, 4, 7, 7, 7, 0, 2, 0}, {2, 0, 1, 2}};
    const auto cpu = RunLoss(Device(), data, -2.5F);
    ExpectClose(RunLoss(device_, data, -2.5F), cpu);
    ExpectClose(RunLoss(device_, data, -2.5F, Mode::Fp32, true), cpu);
    ExpectClose(RunLoss(device_, data, 0.0F), {cpu.loss, std::vector<float>(12, 0.0F)});
}

TEST_F(IluvatarCrossEntropyTest, LargeCommonOffsetPreservesLogSum) {
    const Example data{{2, 3}, {1e8F, 1e8F, 1e8F, -1e8F, -1e8F, -1e8F}, {0, 2}};
    const auto actual = RunLoss(device_, data);
    ExpectClose(actual, RunLoss(Device(), data));
    const float sixth = 1.0F / 6.0F;
    ExpectClose(actual, {std::log(3.0F), {-2 * sixth, sixth, sixth, sixth, sixth, -2 * sixth}});
}

TEST_F(IluvatarCrossEntropyTest, UnderflowedTargetProbabilityStillHasFiniteLoss) {
    // The pinned CPU kernel computes -log(exp(target - max) / sum) and can underflow here.
    const Example data{{1, 3}, {1000, 0, -1000}, {2}};
    ExpectClose(RunLoss(device_, data), {2000.0F, {1, 0, -1}});
}

TEST_F(IluvatarCrossEntropyTest, LongClassAxisAndInt64TailLabel) {
    for (const int64_t classes : {257, 1025}) {
        SCOPED_TRACE(classes);
        Example data{{2, classes}, std::vector<float>(2 * classes), {classes - 1, 0}};
        for (size_t i = 0; i < data.logits.size(); ++i) {
            data.logits[i] = static_cast<float>(static_cast<int>((i * 7) % 29) - 14) * 0.25F;
        }
        data.logits[classes - 1] = 8.0F;
        ExpectClose(RunLoss(device_, data), RunLoss(Device(), data));
    }
}

TEST_F(IluvatarCrossEntropyTest, MoreSamplesThanBlocks) {
    constexpr int64_t rows = 65537;
    Example data{{rows, 2}, std::vector<float>(rows * 2, 0.0F), std::vector<int64_t>(rows, 1)};
    data.logits[2 * rows - 2] = 8.0F;
    data.logits.back() = -8.0F;
    const auto actual = RunLoss(device_, data);
    const double mean = ((rows - 1) * std::log(2.0) + std::log1p(std::exp(16.0))) / rows;
    EXPECT_NEAR(actual.loss, mean, 2e-6);
    ASSERT_EQ(actual.dx.size(), data.logits.size());
    for (int64_t r = 0; r < rows; ++r) {
        const double grad = (r == rows - 1 ? 1.0 / (1.0 + std::exp(-16.0)) : 0.5) / rows;
        EXPECT_NEAR(actual.dx[2 * r], grad, 1e-10) << "row=" << r;
        EXPECT_NEAR(actual.dx[2 * r + 1], -grad, 1e-10) << "row=" << r;
    }
}

TEST_F(IluvatarCrossEntropyTest, SingleClassHasZeroLossAndGradient) {
    ExpectClose(RunLoss(device_, {{3, 1}, {17, -2, 3}, {0, 0, 0}}), {0.0F, {0, 0, 0}});
}

TEST_F(IluvatarCrossEntropyTest, InvalidClassDoesNotWrapOrIndexLogits) {
    // One invalid index per run so another NaN cannot hide an INT64 truncation.
    // The pinned CPU kernel does not bounds-check labels.
    const auto check = [&](DataType label_type, int64_t invalid) {
        SCOPED_TRACE(invalid);
        const auto actual = RunLoss(device_, {{2, 3}, std::vector<float>(6, 0.0F), {0, invalid}, label_type});
        EXPECT_TRUE(std::isnan(actual.loss));
        ASSERT_EQ(actual.dx.size(), 6U);
        EXPECT_NEAR(actual.dx[0], -1.0F / 3, 2e-6F);
        EXPECT_NEAR(actual.dx[1], 1.0F / 6, 2e-6F);
        EXPECT_NEAR(actual.dx[2], 1.0F / 6, 2e-6F);
        for (size_t i = 3; i < actual.dx.size(); ++i) { EXPECT_TRUE(std::isnan(actual.dx[i])) << "element=" << i; }
    };
    check(DataType::kINT64, -1);
    check(DataType::kINT64, 3);
    check(DataType::kINT64, (int64_t{1} << 32) + 1);
    check(DataType::kUINT8, 255);
}

TEST_F(IluvatarCrossEntropyTest, GradientMatchesDoubleFiniteDifferences) {
    const Example data{{2, 4}, {0.5F, 1, -1, 2, -2, 3, 0, 1.25F}, {0, 2}};
    constexpr double h = 1e-4;
    constexpr float upstream = 1.75F;
    std::vector<double> x(data.logits.begin(), data.logits.end());
    Result expected{static_cast<float>(ReferenceLoss(x, data.labels)), {}};
    for (size_t i = 0; i < x.size(); ++i) {
        const double original = x[i];
        x[i] = original + h;
        const double plus = ReferenceLoss(x, data.labels);
        x[i] = original - h;
        const double minus = ReferenceLoss(x, data.labels);
        x[i] = original;
        expected.dx.push_back(static_cast<float>(upstream * (plus - minus) / (2 * h)));
    }
    ExpectClose(RunLoss(device_, data, upstream), expected);
}

TEST_F(IluvatarCrossEntropyTest, BFloat16RoundsOnlyFinalLossAndGradients) {
    // Logits and upstream are exactly representable in BF16.
    for (const auto label_type : {DataType::kINT64, DataType::kUINT8}) {
        const Example data{{2, 3}, {1, -2, 0.5F, 1.25F, 0.25F, -1.5F}, {0, 2}, label_type};
        auto expected = RunLoss(Device(), data, -0.5F);
        expected.loss = static_cast<float>(BF16(expected.loss));
        for (auto &v : expected.dx) { v = static_cast<float>(BF16(v)); }
        ExpectClose(RunLoss(device_, data, -0.5F, Mode::Bf16), expected);
    }
}

TEST_F(IluvatarCrossEntropyTest, AutocastUsesFp32AtFunctionBoundary) {
    const Example data{{2, 3}, {2, -1, 0.5F, -0.25F, 0.75F, 1.5F}, {0, 2}};
    ExpectClose(RunLoss(device_, data, 0.75F, Mode::Autocast), RunLoss(Device(), data, 0.75F));
}

} // namespace
