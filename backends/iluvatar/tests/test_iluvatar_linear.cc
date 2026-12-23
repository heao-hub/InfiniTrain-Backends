#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace {

using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
using infini_train::autograd::Linear;
using infini_train::core::GetDeviceGuardImpl;

struct LinearResult {
    std::vector<float> output;
    std::vector<float> input_grad;
    std::vector<float> weight_grad;
    std::vector<float> bias_grad;
};

std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &values, const std::vector<int64_t> &dims, Device device,
                                   bool requires_grad) {
    auto tensor = std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, device);
    if (requires_grad) {
        tensor->RequiresGrad();
    }
    return tensor;
}

std::vector<float> ToHost(const std::shared_ptr<Tensor> &tensor) {
    Tensor host = tensor->To(Device());
    if (tensor->GetDevice().type() != Device::DeviceType::kCPU) {
        GetDeviceGuardImpl(tensor->GetDevice().type())->SynchronizeDevice(tensor->GetDevice());
    }
    const auto *data = static_cast<const float *>(host.DataPtr());
    return {data, data + host.NumElements()};
}

LinearResult RunLinear(Device device, const std::vector<int64_t> &input_dims, const std::vector<float> &input_values,
                       const std::vector<float> &weight_values, const std::vector<float> &bias_values,
                       const std::vector<float> &grad_values) {
    auto input = MakeTensor(input_values, input_dims, device, true);
    auto weight = MakeTensor(weight_values, {4, 3}, device, true);
    auto bias = MakeTensor(bias_values, {4}, device, true);
    auto grad = MakeTensor(grad_values, input_dims == std::vector<int64_t>{2, 2, 3}
                                         ? std::vector<int64_t>{2, 2, 4}
                                         : std::vector<int64_t>{2, 4},
                           device, false);

    auto output = std::make_shared<Linear>()->Apply({input, weight, bias})[0];
    output->Backward(grad);
    if (device.type() != Device::DeviceType::kCPU) {
        GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    }

    return {
        .output = ToHost(output),
        .input_grad = ToHost(input->grad()),
        .weight_grad = ToHost(weight->grad()),
        .bias_grad = ToHost(bias->grad()),
    };
}

void ExpectVectorNear(const std::vector<float> &actual, const std::vector<float> &expected, float tolerance = 1e-4F) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], tolerance) << "element=" << i;
    }
}

TEST(IluvatarLinearTest, ForwardAndBackwardMatchesCpu) {
    const Device iluvatar(Device::DeviceType::kPrivateUse1, 0);
    auto *impl = GetDeviceGuardImpl(iluvatar.type());
    ASSERT_NE(impl, nullptr);
    ASSERT_GT(impl->DeviceCount(), 0);

    const std::vector<int64_t> input_dims = {2, 2, 3};
    const std::vector<float> input = {
        1.0F, 2.0F, 3.0F,  -1.0F, 0.5F, 2.0F,
        0.25F, -2.0F, 1.5F, 3.0F, 1.0F, -0.5F,
    };
    const std::vector<float> weight = {
        1.0F, -2.0F, 0.5F,  0.25F, 1.5F, -1.0F,
        -2.0F, 0.5F, 1.0F,  1.25F, -0.75F, 2.0F,
    };
    const std::vector<float> bias = {0.5F, -1.0F, 2.0F, 0.25F};
    const std::vector<float> grad(16, 1.0F);

    const auto cpu = RunLinear(Device(), input_dims, input, weight, bias, grad);
    const auto device = RunLinear(iluvatar, input_dims, input, weight, bias, grad);

    ExpectVectorNear(device.output, cpu.output);
    ExpectVectorNear(device.input_grad, cpu.input_grad);
    ExpectVectorNear(device.weight_grad, cpu.weight_grad);
    ExpectVectorNear(device.bias_grad, cpu.bias_grad);
}

} // namespace
