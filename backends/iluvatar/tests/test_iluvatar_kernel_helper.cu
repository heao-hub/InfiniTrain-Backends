#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "common/kernel_helper.cuh"
#include "runtime/iluvatar_runtime_common.h"

namespace {

namespace math = infini_train::common::iluvatar;
using infini_train::Device;
using infini_train::Tensor;

// One thread per probe. Widen the results only after the helper has returned T.
template <typename T> __global__ void ProbeMath(float *out, float x, float y, float delta) {
    const T a = math::Cast<T>(x);
    const T b = math::Cast<T>(y);
    out[0] = math::ToFloat(math::Neg(a));
    out[1] = math::ToFloat(math::Reciprocal(a));
    out[2] = math::ToFloat(math::Sin(a));
    out[3] = math::ToFloat(math::Cos(a));
    out[4] = math::ToFloat(math::Tanh(a));
    out[5] = math::ToFloat(math::Pow(a, b));
    out[6] = math::ToFloat(math::Sqrt(a));
    out[7] = math::ToFloat(math::Rsqrt(a));
    out[8] = math::ToFloat(math::Exp(a));
    out[9] = math::ToFloat(math::Log(a));
    out[10] = math::ToFloat(math::Add(a, b));
    out[11] = math::ToFloat(math::Sub(a, b));
    out[12] = math::ToFloat(math::Mul(a, b));
    out[13] = math::ToFloat(math::Div(a, b));
    out[14] = math::ToFloat(math::Sigmoid(a));
    out[15] = math::ToFloat(math::Max(a, b));
    out[16] = math::ToFloat(math::Min(a, b));
    out[17] = math::ToFloat(math::Fma(math::Cast<T>(1.0F + delta), math::Cast<T>(1.0F - delta), math::Cast<T>(-1.0F)));
}

template <typename Native, typename Reference> void CheckMath(float x, float y, float delta) {
    const Device device(Device::DeviceType::kPrivateUse1, 0);
    auto *impl = infini_train::core::GetDeviceGuardImpl(device.type());
    ASSERT_NE(impl, nullptr);
    ASSERT_GT(impl->DeviceCount(), 0);
    infini_train::core::DeviceGuard guard(device);
    auto *stream = dynamic_cast<infini_train::core::iluvatar::IluvatarStream *>(impl->GetStream(device));
    ASSERT_NE(stream, nullptr);

    struct Expected {
        const char *name;
        float value;
    };
    const std::array<Expected, 17> expected{{{"Neg", -x},
                                             {"Reciprocal", 1.0F / x},
                                             {"Sin", std::sin(x)},
                                             {"Cos", std::cos(x)},
                                             {"Tanh", std::tanh(x)},
                                             {"Pow", std::pow(x, y)},
                                             {"Sqrt", std::sqrt(x)},
                                             {"Rsqrt", 1.0F / std::sqrt(x)},
                                             {"Exp", std::exp(x)},
                                             {"Log", std::log(x)},
                                             {"Add", x + y},
                                             {"Sub", x - y},
                                             {"Mul", x * y},
                                             {"Div", x / y},
                                             {"Sigmoid", 1.0F / (1.0F + std::exp(-x))},
                                             {"Max", std::fmax(x, y)},
                                             {"Min", std::fmin(x, y)}}};
    auto out = std::make_shared<Tensor>(std::vector<int64_t>{18}, infini_train::DataType::kFLOAT32, device);
    ProbeMath<Native><<<1, 1, 0, stream->cuda_stream()>>>(static_cast<float *>(out->DataPtr()), x, y, delta);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    const auto host = out->To(Device());
    impl->SynchronizeStream(stream);
    const auto *values = static_cast<const float *>(host.DataPtr());
    for (size_t i = 0; i < expected.size(); ++i) {
        const float ref = static_cast<float>(Reference(expected[i].value));
        EXPECT_NEAR(values[i], ref, 2e-6F + 2e-5F * std::abs(ref)) << expected[i].name;
    }
    // (1+d)*(1-d)-1 loses the residual if the product rounds before the addition.
    EXPECT_EQ(values[17], -delta * delta) << "Fma";
}

TEST(IluvatarKernelHelperTest, Float32) { CheckMath<float, float>(1.375F, -3.0F, 0x1p-13F); }

TEST(IluvatarKernelHelperTest, Float16) { CheckMath<__half, infini_train::FP16>(0.625F, 2.0F, 0x1p-7F); }

TEST(IluvatarKernelHelperTest, BFloat16) { CheckMath<__nv_bfloat16, infini_train::BF16>(1.375F, -3.0F, 0x1p-7F); }

} // namespace
