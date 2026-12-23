#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <glog/logging.h>

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

namespace {

using infini_train::DataType;
using infini_train::Device;
using infini_train::Dispatcher;
using infini_train::Tensor;
using infini_train::core::GetDeviceGuardImpl;

constexpr Device::DeviceType kIluvatarDevice = Device::DeviceType::kPrivateUse1;
constexpr int kBatchSize = 4;
constexpr int kInputFeatures = 784;
constexpr int kHiddenFeatures = 30;
constexpr int kNumClasses = 10;
constexpr int kSteps = 10;
constexpr float kLearningRate = 0.05F;

std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &values, const std::vector<int64_t> &dims,
                                   Device device, bool requires_grad = false) {
    auto host = std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32);
    auto tensor = std::make_shared<Tensor>(host->To(device));
    if (requires_grad) {
        tensor->RequiresGrad();
    }
    return tensor;
}

std::shared_ptr<Tensor> MakeTarget(const std::vector<uint8_t> &values, Device device) {
    const std::vector<int64_t> dims = {static_cast<int64_t>(values.size())};
    auto host = std::make_shared<Tensor>(dims, DataType::kUINT8);
    std::copy(values.begin(), values.end(), static_cast<uint8_t *>(host->DataPtr()));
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
        const float tolerance = atol + rtol * std::fabs(expected[index]);
        EXPECT_NEAR(actual[index], expected[index], tolerance) << name << " element=" << index;
    }
}

struct StepRecord {
    float loss = 0.0F;
    std::vector<float> w1_grad;
    std::vector<float> b1_grad;
    std::vector<float> w2_grad;
    std::vector<float> b2_grad;
    std::vector<float> w1;
    std::vector<float> b1;
    std::vector<float> w2;
    std::vector<float> b2;
};

struct TrainingTrace {
    std::vector<StepRecord> steps;
};

struct PrimitiveResult {
    std::vector<float> sigmoid_output;
    std::vector<float> sigmoid_grad;
    float cross_entropy_loss = 0.0F;
    std::vector<float> cross_entropy_grad;
};

std::vector<float> MakeInput() {
    std::vector<float> values(kBatchSize * kInputFeatures);
    for (size_t index = 0; index < values.size(); ++index) {
        const int pattern = static_cast<int>((index * 37 + 11) % 101) - 50;
        values[index] = static_cast<float>(pattern) / 50.0F;
    }
    return values;
}

std::vector<float> MakeParameters(size_t count, int multiplier, float scale) {
    std::vector<float> values(count);
    for (size_t index = 0; index < count; ++index) {
        const int pattern = static_cast<int>((index * multiplier + 7) % 29) - 14;
        values[index] = static_cast<float>(pattern) * scale;
    }
    return values;
}

PrimitiveResult RunPrimitives(Device device) {
    auto sigmoid_input = MakeTensor({-2.0F, -0.5F, 0.0F, 0.75F, 1.5F, 3.0F}, {2, 3}, device, true);
    auto sigmoid_upstream = MakeTensor({1.0F, -0.5F, 0.25F, 2.0F, 1.0F, -1.0F}, {2, 3}, device);
    auto sigmoid_output = std::make_shared<infini_train::autograd::Sigmoid>()->Apply({sigmoid_input})[0];
    sigmoid_output->Backward(sigmoid_upstream);

    auto logits = MakeTensor({2.0F, -1.0F, 0.5F, -0.25F, 0.75F, 1.5F}, {2, 3}, device, true);
    auto target = MakeTarget({0, 2}, device);
    auto loss = std::make_shared<infini_train::autograd::CrossEntropy>()->Apply({logits, target})[0];
    loss->Backward();

    if (device.type() != Device::DeviceType::kCPU) {
        GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    }
    return {
        .sigmoid_output = ToHost(sigmoid_output),
        .sigmoid_grad = ToHost(sigmoid_input->grad()),
        .cross_entropy_loss = ToHost(loss)[0],
        .cross_entropy_grad = ToHost(logits->grad()),
    };
}

TrainingTrace RunTraining(Device device) {
    const auto input_values = MakeInput();
    const std::vector<uint8_t> labels = {0, 1, 2, 3};
    const auto w1_values = MakeParameters(kHiddenFeatures * kInputFeatures, 13, 0.002F);
    const auto b1_values = MakeParameters(kHiddenFeatures, 5, 0.01F);
    const auto w2_values = MakeParameters(kNumClasses * kHiddenFeatures, 17, 0.004F);
    const auto b2_values = MakeParameters(kNumClasses, 7, 0.01F);

    auto input = MakeTensor(input_values, {kBatchSize, kInputFeatures}, device);
    auto target = MakeTarget(labels, device);
    auto w1 = MakeTensor(w1_values, {kHiddenFeatures, kInputFeatures}, device, true);
    auto b1 = MakeTensor(b1_values, {kHiddenFeatures}, device, true);
    auto w2 = MakeTensor(w2_values, {kNumClasses, kHiddenFeatures}, device, true);
    auto b2 = MakeTensor(b2_values, {kNumClasses}, device, true);

    std::vector<std::shared_ptr<Tensor>> parameters = {w1, b1, w2, b2};
    infini_train::optimizers::SGD optimizer(parameters, kLearningRate);
    TrainingTrace trace;
    trace.steps.reserve(kSteps);

    for (int step = 0; step < kSteps; ++step) {
        optimizer.ZeroGrad();

        auto first = std::make_shared<infini_train::autograd::Linear>()->Apply({input, w1, b1})[0];
        auto hidden = std::make_shared<infini_train::autograd::Sigmoid>()->Apply({first})[0];
        auto logits = std::make_shared<infini_train::autograd::Linear>()->Apply({hidden, w2, b2})[0];
        auto loss = std::make_shared<infini_train::autograd::CrossEntropy>()->Apply({logits, target})[0];
        loss->Backward();

        if (device.type() != Device::DeviceType::kCPU) {
            GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
        }

        StepRecord record;
        record.loss = ToHost(loss)[0];
        record.w1_grad = ToHost(w1->grad());
        record.b1_grad = ToHost(b1->grad());
        record.w2_grad = ToHost(w2->grad());
        record.b2_grad = ToHost(b2->grad());

        optimizer.Step();
        if (device.type() != Device::DeviceType::kCPU) {
            GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
        }
        record.w1 = ToHost(w1);
        record.b1 = ToHost(b1);
        record.w2 = ToHost(w2);
        record.b2 = ToHost(b2);
        trace.steps.push_back(std::move(record));
    }
    return trace;
}

TEST(IluvatarFp32TrainingTest, MlpTrainingMatchesCpu) {
    const Device iluvatar(kIluvatarDevice, 0);
    auto *impl = GetDeviceGuardImpl(kIluvatarDevice);
    ASSERT_NE(impl, nullptr);
    ASSERT_GT(impl->DeviceCount(), 0);

    // Use InfiniTrain's CPU kernels as the primary reference. Both runs use
    // the same fixed MNIST-shaped batch, parameters, labels, and SGD rate.
    const auto cpu = RunTraining(Device());
    const auto device = RunTraining(iluvatar);
    ASSERT_EQ(device.steps.size(), cpu.steps.size());
    ASSERT_FALSE(cpu.steps.empty());

    for (size_t step = 0; step < cpu.steps.size(); ++step) {
        const auto &expected = cpu.steps[step];
        const auto &actual = device.steps[step];
        EXPECT_NEAR(actual.loss, expected.loss, 1e-5F + 1e-4F * std::fabs(expected.loss))
            << "loss step=" << step;
        ExpectVectorNear(actual.w1_grad, expected.w1_grad, 1e-5F, 1e-4F, "w1_grad step=" + std::to_string(step));
        ExpectVectorNear(actual.b1_grad, expected.b1_grad, 1e-5F, 1e-4F, "b1_grad step=" + std::to_string(step));
        ExpectVectorNear(actual.w2_grad, expected.w2_grad, 1e-5F, 1e-4F, "w2_grad step=" + std::to_string(step));
        ExpectVectorNear(actual.b2_grad, expected.b2_grad, 1e-5F, 1e-4F, "b2_grad step=" + std::to_string(step));
        ExpectVectorNear(actual.w1, expected.w1, 1e-5F, 1e-4F, "w1 step=" + std::to_string(step));
        ExpectVectorNear(actual.b1, expected.b1, 1e-5F, 1e-4F, "b1 step=" + std::to_string(step));
        ExpectVectorNear(actual.w2, expected.w2, 1e-5F, 1e-4F, "w2 step=" + std::to_string(step));
        ExpectVectorNear(actual.b2, expected.b2, 1e-5F, 1e-4F, "b2 step=" + std::to_string(step));

        EXPECT_TRUE(std::isfinite(actual.loss));
    }

    EXPECT_LT(device.steps.back().loss, device.steps.front().loss);
}

TEST(IluvatarFp32TrainingTest, PrimitiveAutogradMatchesCpu) {
    const Device iluvatar(kIluvatarDevice, 0);
    auto *impl = GetDeviceGuardImpl(kIluvatarDevice);
    ASSERT_NE(impl, nullptr);
    ASSERT_GT(impl->DeviceCount(), 0);

    const auto cpu = RunPrimitives(Device());
    const auto device = RunPrimitives(iluvatar);
    ExpectVectorNear(device.sigmoid_output, cpu.sigmoid_output, 2e-6F, 2e-5F, "sigmoid output");
    ExpectVectorNear(device.sigmoid_grad, cpu.sigmoid_grad, 2e-6F, 2e-5F, "sigmoid gradient");
    EXPECT_NEAR(device.cross_entropy_loss, cpu.cross_entropy_loss,
                2e-6F + 2e-5F * std::fabs(cpu.cross_entropy_loss));
    ExpectVectorNear(device.cross_entropy_grad, cpu.cross_entropy_grad, 2e-6F, 2e-5F,
                     "cross entropy gradient");
}

TEST(IluvatarFp32TrainingTest, AccumulateGradAddsExistingGradient) {
    const Device device(kIluvatarDevice, 0);
    auto *impl = GetDeviceGuardImpl(kIluvatarDevice);
    ASSERT_NE(impl, nullptr);
    ASSERT_GT(impl->DeviceCount(), 0);

    auto gradient = MakeTensor({1.0F, 2.0F, 3.0F, 4.0F}, {4}, device);
    auto accumulator = MakeTensor({0.0F, 0.0F, 0.0F, 0.0F}, {4}, device);
    Dispatcher::Instance().Call<void>({kIluvatarDevice, "AccumulateGrad"}, gradient, 1.0F, accumulator);
    Dispatcher::Instance().Call<void>({kIluvatarDevice, "AccumulateGrad"}, gradient, 0.5F, accumulator);
    impl->SynchronizeDevice(device);

    ExpectVectorNear(ToHost(accumulator), {1.5F, 3.0F, 4.5F, 6.0F}, 1e-6F, 1e-6F, "accumulator");
}

} // namespace
