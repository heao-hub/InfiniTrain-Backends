#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "runtime/iluvatar_runtime_common.h"

namespace {

using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
using infini_train::core::DeviceGuard;
using infini_train::core::DeviceGuardImpl;
using infini_train::core::Event;
using infini_train::core::GetDeviceGuardImpl;
using infini_train::core::MemcpyKind;
using infini_train::core::RuntimeStatus;
using infini_train::core::Stream;

constexpr Device::DeviceType kDeviceType = Device::DeviceType::kPrivateUse1;

class IluvatarRuntimeTest : public ::testing::Test {
protected:
    void SetUp() override {
        impl_ = GetDeviceGuardImpl(kDeviceType);
        ASSERT_NE(impl_, nullptr);
        ASSERT_GT(impl_->DeviceCount(), 0);
        device_ = Device(kDeviceType, 0);
    }

    DeviceGuardImpl *impl_ = nullptr;
    Device device_;
};

void ExpectClose(const std::vector<float> &actual, const std::vector<float> &expected, float tolerance = 1e-5F) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], tolerance) << "element=" << i;
    }
}

TEST_F(IluvatarRuntimeTest, DeviceGuardAndAsyncMemoryCopies) {
    constexpr size_t kElements = 1024;
    constexpr size_t kBytes = kElements * sizeof(float);
    std::vector<float> host(kElements);
    for (size_t i = 0; i < host.size(); ++i) {
        host[i] = static_cast<float>(i) * 0.25F - 3.0F;
    }

    Device original = impl_->GetDevice();
    {
        DeviceGuard guard(device_);
        EXPECT_EQ(impl_->GetDevice(), device_);

        Stream *stream = impl_->GetStream(device_);
        ASSERT_NE(stream, nullptr);

        void *device_ptr = nullptr;
        impl_->MallocAsync(&device_ptr, kBytes, stream);
        ASSERT_NE(device_ptr, nullptr);

        impl_->MemcpyAsync(device_ptr, host.data(), kBytes, MemcpyKind::kH2D, stream);
        impl_->FreeAsync(device_ptr, stream);
        impl_->SynchronizeStream(stream);
    }
    EXPECT_EQ(impl_->GetDevice(), original);
}

TEST_F(IluvatarRuntimeTest, MemoryCopiesAndSynchronousFree) {
    constexpr size_t kElements = 1024;
    constexpr size_t kBytes = kElements * sizeof(float);
    std::vector<float> host(kElements);
    for (size_t i = 0; i < host.size(); ++i) {
        host[i] = static_cast<float>(i) * 0.25F - 3.0F;
    }

    DeviceGuard guard(device_);
    Stream *stream = impl_->GetStream(device_);
    ASSERT_NE(stream, nullptr);

    void *device_ptr = nullptr;
    impl_->MallocAsync(&device_ptr, kBytes, stream);
    ASSERT_NE(device_ptr, nullptr);
    impl_->MemcpyAsync(device_ptr, host.data(), kBytes, MemcpyKind::kH2D, stream);

    std::vector<float> roundtrip(kElements, 0.0F);
    impl_->MemcpyAsync(roundtrip.data(), device_ptr, kBytes, MemcpyKind::kD2H, stream);
    impl_->SynchronizeStream(stream);
    ExpectClose(roundtrip, host);

    void *device_copy = nullptr;
    impl_->MallocAsync(&device_copy, kBytes, stream);
    ASSERT_NE(device_copy, nullptr);
    impl_->MemcpyAsync(device_copy, device_ptr, kBytes, MemcpyKind::kD2D, stream);
    std::fill(roundtrip.begin(), roundtrip.end(), 0.0F);
    impl_->MemcpyAsync(roundtrip.data(), device_copy, kBytes, MemcpyKind::kD2H, stream);
    impl_->SynchronizeStream(stream);
    ExpectClose(roundtrip, host);

    void *zero_ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(1));
    impl_->MallocAsync(&zero_ptr, 0, stream);
    EXPECT_EQ(zero_ptr, nullptr);

    void *sync_ptr = nullptr;
    impl_->Malloc(&sync_ptr, 256);
    ASSERT_NE(sync_ptr, nullptr);
    impl_->Free(sync_ptr);

    impl_->FreeAsync(device_copy, stream);
    impl_->FreeAsync(device_ptr, stream);
    impl_->SynchronizeStream(stream);
}

TEST_F(IluvatarRuntimeTest, CrossStreamEventOrdering) {
    constexpr size_t kElements = 256;
    constexpr size_t kBytes = kElements * sizeof(float);
    std::vector<float> host(kElements, 7.25F);
    std::vector<float> result(kElements, 0.0F);

    DeviceGuard guard(device_);
    Stream *producer = impl_->CreateStream(device_);
    Stream *consumer = impl_->CreateStream(device_);
    ASSERT_NE(producer, nullptr);
    ASSERT_NE(consumer, nullptr);

    Event *ready = nullptr;
    impl_->EventCreate(&ready);
    ASSERT_NE(ready, nullptr);

    void *device_ptr = nullptr;
    impl_->MallocAsync(&device_ptr, kBytes, producer);
    ASSERT_NE(device_ptr, nullptr);
    impl_->MemcpyAsync(device_ptr, host.data(), kBytes, MemcpyKind::kH2D, producer);
    impl_->EventRecord(ready, producer);
    impl_->StreamWaitEvent(consumer, ready, 0);
    impl_->MemcpyAsync(result.data(), device_ptr, kBytes, MemcpyKind::kD2H, consumer);
    impl_->SynchronizeStream(consumer);

    ExpectClose(result, host);
    EXPECT_EQ(impl_->EventQuery(ready), RuntimeStatus::kSuccess);
    EXPECT_EQ(impl_->EventSynchronize(ready), RuntimeStatus::kSuccess);

    impl_->FreeAsync(device_ptr, producer);
    impl_->SynchronizeStream(producer);
    impl_->EventDestroy(ready);
    impl_->DestroyStream(consumer);
    impl_->DestroyStream(producer);
}

TEST_F(IluvatarRuntimeTest, FillCastAndBlasNumerics) {
    constexpr int kElements = 256;
    DeviceGuard guard(device_);

    auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{kElements}, DataType::kFLOAT32, device_);
    tensor->Fill(2.5F);
    // Tensor::To(DataType) returns by value, while its implementation uses
    // shared_from_this(). Keep every intermediate Tensor under shared ownership
    // before invoking another Tensor method.
    auto bf16 = std::make_shared<Tensor>(tensor->To(DataType::kBFLOAT16));
    auto restored = std::make_shared<Tensor>(bf16->To(DataType::kFLOAT32));
    auto host = std::make_shared<Tensor>(restored->To(Device(Device::DeviceType::kCPU, 0)));
    impl_->SynchronizeDevice(device_);

    const auto *host_data = static_cast<const float *>(host->DataPtr());
    for (int i = 0; i < kElements; ++i) {
        EXPECT_NEAR(host_data[i], 2.5F, 0.02F) << "element=" << i;
    }

    Stream *stream = impl_->GetStream(device_);
    void *device_ptr = nullptr;
    impl_->MallocAsync(&device_ptr, kElements * sizeof(float), stream);
    ASSERT_NE(device_ptr, nullptr);
    std::vector<float> input(kElements, 1.5F);
    impl_->MemcpyAsync(device_ptr, input.data(), input.size() * sizeof(float), MemcpyKind::kH2D, stream);

    auto *blas = dynamic_cast<infini_train::core::iluvatar::IluvatarBlasHandle *>(impl_->GetBlasHandle(device_));
    ASSERT_NE(blas, nullptr);
    const float alpha = 2.0F;
    ASSERT_EQ(cublasSscal(blas->cublas_handle(), kElements, &alpha, static_cast<float *>(device_ptr), 1),
              CUBLAS_STATUS_SUCCESS);

    std::vector<float> output(kElements, 0.0F);
    impl_->MemcpyAsync(output.data(), device_ptr, output.size() * sizeof(float), MemcpyKind::kD2H, stream);
    impl_->SynchronizeStream(stream);
    ExpectClose(output, std::vector<float>(kElements, 3.0F));
    impl_->FreeAsync(device_ptr, stream);
    impl_->SynchronizeStream(stream);
}

TEST_F(IluvatarRuntimeTest, MemoryPoolHighWatermarks) {
    constexpr size_t kBytes = 4 * 1024 * 1024;
    DeviceGuard guard(device_);
    Stream *stream = impl_->GetStream(device_);
    impl_->ResetMemPoolHighWatermarks(device_);

    void *device_ptr = nullptr;
    impl_->MallocAsync(&device_ptr, kBytes, stream);
    ASSERT_NE(device_ptr, nullptr);
    impl_->SynchronizeStream(stream);

    const auto during = impl_->GetMemPoolPeakMB(device_);
    EXPECT_GE(during.second, during.first);
    EXPECT_GT(during.second, 0U);

    impl_->FreeAsync(device_ptr, stream);
    impl_->SynchronizeStream(stream);
    impl_->ResetMemPoolHighWatermarks(device_);
    const auto after = impl_->GetMemPoolPeakMB(device_);
    EXPECT_EQ(after.first, 0U);
    EXPECT_EQ(after.second, 0U);
}

} // namespace
