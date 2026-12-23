#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/src/kernels/common/gemm.h"

namespace {

using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
using infini_train::Dispatcher;
using infini_train::core::GetDeviceGuardImpl;
using infini_train::kernels::GemmParams;
using infini_train::kernels::GemmTranspose;

constexpr Device::DeviceType kDeviceType = Device::DeviceType::kPrivateUse1;

void ExpectNear(const Tensor &actual, const std::vector<float> &expected, float tolerance = 1e-5F) {
    ASSERT_EQ(actual.Dtype(), DataType::kFLOAT32);
    ASSERT_EQ(actual.NumElements(), expected.size());
    const auto *values = static_cast<const float *>(actual.DataPtr());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(values[i], expected[i], tolerance) << "element=" << i;
    }
}

std::shared_ptr<Tensor> ToDevice(const std::vector<float> &values, const std::vector<int64_t> &dims, Device device) {
    auto host = std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32);
    return std::make_shared<Tensor>(host->To(device));
}

TEST(IluvatarGemmTest, Fp32RowMajorLogicalProduct) {
    const Device device(kDeviceType, 0);
    auto *impl = GetDeviceGuardImpl(kDeviceType);
    ASSERT_NE(impl, nullptr);
    ASSERT_GT(impl->DeviceCount(), 0);

    // A is 3x4 and B is 4x2 in framework row-major layout. The GemmParams
    // call below uses the equivalent column-major B^T * A^T formulation.
    constexpr int m = 3;
    constexpr int n = 2;
    constexpr int k = 4;
    const std::vector<float> a_values = {
        1.0F, 2.0F, 3.0F, 4.0F,
        5.0F, 6.0F, 7.0F, 8.0F,
        9.0F, 10.0F, 11.0F, 12.0F,
    };
    const std::vector<float> b_values = {
        13.0F, 14.0F,
        15.0F, 16.0F,
        17.0F, 18.0F,
        19.0F, 20.0F,
    };
    auto a = ToDevice(a_values, {m, k}, device);
    auto b = ToDevice(b_values, {k, n}, device);
    auto output = std::make_shared<Tensor>(std::vector<int64_t>{m, n}, DataType::kFLOAT32, device);
    output->Fill(0.0F);

    // Treat B (row-major KxN) as a column-major NxK matrix and A (row-major
    // MxK) as a column-major KxM matrix. The resulting column-major C is the
    // transpose of the desired row-major A*B result.
    Dispatcher::Instance().Call<void>(
        {kDeviceType, "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = n,
            .n = m,
            .k = k,
            .A = b->DataPtr(),
            .lda = n,
            .B = a->DataPtr(),
            .ldb = k,
            .C = output->DataPtr(),
            .ldc = n,
            .alpha = 1.0F,
            .beta = 0.0F,
            .batch_count = 1,
            .stride_a = 0,
            .stride_b = 0,
            .stride_c = 0,
            .input_dtype = DataType::kFLOAT32,
            .output_dtype = DataType::kFLOAT32,
        });

    impl->SynchronizeDevice(device);
    Tensor output_host = output->To(Device());
    impl->SynchronizeDevice(device);
    ExpectNear(output_host, {
        170.0F, 180.0F,
        426.0F, 452.0F,
        682.0F, 724.0F,
    });
}

TEST(IluvatarGemmTest, Fp32StridedBatched) {
    const Device device(kDeviceType, 0);
    auto *impl = GetDeviceGuardImpl(kDeviceType);
    ASSERT_NE(impl, nullptr);
    ASSERT_GT(impl->DeviceCount(), 0);

    constexpr int batch = 2;
    constexpr int m = 2;
    constexpr int n = 3;
    constexpr int k = 2;
    const std::vector<float> a_values = {
        1.0F, 2.0F, 3.0F, 4.0F,
        -1.0F, 2.0F, 5.0F, -3.0F,
    };
    const std::vector<float> b_values = {
        5.0F, 6.0F, 7.0F, 8.0F, 9.0F, 10.0F,
        2.0F, -1.0F, 4.0F, 3.0F, -2.0F, 5.0F,
    };
    auto a = ToDevice(a_values, {batch, m, k}, device);
    auto b = ToDevice(b_values, {batch, k, n}, device);
    auto output = std::make_shared<Tensor>(std::vector<int64_t>{batch, m, n}, DataType::kFLOAT32, device);
    output->Fill(0.0F);

    Dispatcher::Instance().Call<void>(
        {kDeviceType, "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = n,
            .n = m,
            .k = k,
            .A = b->DataPtr(),
            .lda = n,
            .B = a->DataPtr(),
            .ldb = k,
            .C = output->DataPtr(),
            .ldc = n,
            .alpha = 1.0F,
            .beta = 0.0F,
            .batch_count = batch,
            .stride_a = n * k,
            .stride_b = k * m,
            .stride_c = n * m,
            .input_dtype = DataType::kFLOAT32,
            .output_dtype = DataType::kFLOAT32,
        });

    impl->SynchronizeDevice(device);
    Tensor output_host = output->To(Device());
    impl->SynchronizeDevice(device);
    ExpectNear(output_host, {
        21.0F, 24.0F, 27.0F,
        47.0F, 54.0F, 61.0F,
        4.0F, -3.0F, 6.0F,
        1.0F, 1.0F, 5.0F,
    });
}

} // namespace
