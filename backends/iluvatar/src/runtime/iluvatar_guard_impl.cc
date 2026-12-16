#include "runtime/iluvatar_guard_impl.h"

#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/device.h"

#include "common/common_iluvatar.h"
#include "runtime/iluvatar_runtime_common.h"

namespace infini_train::core::iluvatar {
namespace {

constexpr size_t kBytesPerMB = 1024ULL * 1024ULL;

// Per-device caches are filled on first use so that a process only creates
// contexts on the devices it actually selects.
int g_device_count = 0;
std::vector<std::unique_ptr<IluvatarStream>> g_iluvatar_streams;
std::vector<std::unique_ptr<IluvatarBlasHandle>> g_iluvatar_blas_handles;
std::vector<std::unique_ptr<std::once_flag>> g_device_stream_flags;
std::vector<std::unique_ptr<std::once_flag>> g_device_handle_flags;

void CheckIluvatarDevice(Device device) {
    CHECK(device.type() == Device::DeviceType::kPrivateUse1)
        << std::format("IluvatarGuardImpl expects PrivateUse1 device, but got type={} index={}",
                       static_cast<int>(device.type()), device.index());
    const int idx = device.index();
    CHECK(idx >= 0 && static_cast<size_t>(idx) < g_iluvatar_streams.size())
        << std::format("Iluvatar device index {} is out of range [0, {}).", idx, g_iluvatar_streams.size());
}

cudaEvent_t GetCudaEvent(Event *event) {
    auto *iluvatar_event = dynamic_cast<IluvatarEvent *>(event);
    CHECK_NOTNULL(iluvatar_event);
    return iluvatar_event->cuda_event();
}

cudaStream_t GetCudaStream(Stream *stream) {
    auto *iluvatar_stream = dynamic_cast<IluvatarStream *>(stream);
    CHECK_NOTNULL(iluvatar_stream);
    return iluvatar_stream->cuda_stream();
}

// Reports the free and total device memory alongside an allocation failure.
void CheckAllocation(cudaError_t status, size_t size) {
    if (status == cudaErrorMemoryAllocation) {
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ILUVATAR_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        LOG(FATAL) << "Iluvatar allocation failed: requested_bytes=" << size << " free_bytes=" << free_bytes
                   << " total_bytes=" << total_bytes;
    }
    ILUVATAR_CUDA_CHECK(status);
}

cudaMemcpyKind ToCudaMemcpyKind(MemcpyKind kind) {
    switch (kind) {
    case MemcpyKind::kH2D:
        return cudaMemcpyHostToDevice;
    case MemcpyKind::kD2H:
        return cudaMemcpyDeviceToHost;
    case MemcpyKind::kD2D:
        return cudaMemcpyDeviceToDevice;
    default:
        LOG(FATAL) << std::format("IluvatarGuardImpl got invalid MemcpyKind={}", MemcpyKindToString(kind));
    }
    return cudaMemcpyHostToDevice;
}

} // namespace

void IluvatarGuardImpl::Initialize() {
    std::call_once(initialize_flag_, []() {
        int device_count = 0;
        ILUVATAR_CUDA_CHECK(cudaGetDeviceCount(&device_count));
        CHECK_GT(device_count, 0) << "No Iluvatar devices are available.";
        CHECK_LE(device_count, static_cast<int>(std::numeric_limits<int8_t>::max()) + 1)
            << "Iluvatar device count exceeds InfiniTrain's Device index range.";

        g_device_count = device_count;
        g_iluvatar_streams.resize(device_count);
        g_iluvatar_blas_handles.resize(device_count);
        for (int i = 0; i < device_count; ++i) {
            g_device_stream_flags.push_back(std::make_unique<std::once_flag>());
            g_device_handle_flags.push_back(std::make_unique<std::once_flag>());
        }
    });
}

void IluvatarGuardImpl::InitSingleStream(Device device) {
    CheckIluvatarDevice(device);

    int current_device = -1;
    ILUVATAR_CUDA_CHECK(cudaGetDevice(&current_device));
    ILUVATAR_CUDA_CHECK(cudaSetDevice(device.index()));

    g_iluvatar_streams[device.index()] = std::make_unique<IluvatarStream>();

    ILUVATAR_CUDA_CHECK(cudaSetDevice(current_device));
}

void IluvatarGuardImpl::InitSingleHandle(Device device) {
    CheckIluvatarDevice(device);

    int current_device = -1;
    ILUVATAR_CUDA_CHECK(cudaGetDevice(&current_device));
    ILUVATAR_CUDA_CHECK(cudaSetDevice(device.index()));

    std::call_once(*g_device_stream_flags.at(device.index()), InitSingleStream, device);
    g_iluvatar_blas_handles[device.index()]
        = std::make_unique<IluvatarBlasHandle>(g_iluvatar_streams.at(device.index()).get());

    ILUVATAR_CUDA_CHECK(cudaSetDevice(current_device));
}

// device
Device IluvatarGuardImpl::GetDevice() const {
    int current_device = -1;
    ILUVATAR_CUDA_CHECK(cudaGetDevice(&current_device));
    return Device(Device::DeviceType::kPrivateUse1, current_device);
}

void IluvatarGuardImpl::SetDevice(Device device) const {
    CheckIluvatarDevice(device);
    ILUVATAR_CUDA_CHECK(cudaSetDevice(device.index()));
}

int IluvatarGuardImpl::DeviceCount() const { return g_device_count; }

Device::DeviceType IluvatarGuardImpl::Type() const { return Device::DeviceType::kPrivateUse1; }

// stream
Stream *IluvatarGuardImpl::GetStream(Device device) const {
    CheckIluvatarDevice(device);
    std::call_once(*g_device_stream_flags.at(device.index()), InitSingleStream, device);
    return g_iluvatar_streams.at(device.index()).get();
}

Stream *IluvatarGuardImpl::CreateStream(Device device) const {
    CheckIluvatarDevice(device);

    int current_device = -1;
    ILUVATAR_CUDA_CHECK(cudaGetDevice(&current_device));
    ILUVATAR_CUDA_CHECK(cudaSetDevice(device.index()));

    Stream *stream = new IluvatarStream();

    ILUVATAR_CUDA_CHECK(cudaSetDevice(current_device));
    return stream;
}

Stream *IluvatarGuardImpl::CreateStreamWithPriority(Device device, int priority) const {
    CheckIluvatarDevice(device);

    int current_device = -1;
    ILUVATAR_CUDA_CHECK(cudaGetDevice(&current_device));
    ILUVATAR_CUDA_CHECK(cudaSetDevice(device.index()));

    Stream *stream = new IluvatarStream(priority);

    ILUVATAR_CUDA_CHECK(cudaSetDevice(current_device));
    return stream;
}

void IluvatarGuardImpl::DestroyStream(Stream *stream) const {
    if (stream == nullptr) {
        return;
    }
    auto *iluvatar_stream = dynamic_cast<IluvatarStream *>(stream);
    CHECK_NOTNULL(iluvatar_stream);
    ILUVATAR_CUDA_CHECK(cudaStreamDestroy(iluvatar_stream->cuda_stream()));
    delete iluvatar_stream;
}

void IluvatarGuardImpl::GetStreamPriorityRange(int *low, int *high) const {
    ILUVATAR_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(low, high));
}

// event
void IluvatarGuardImpl::EventCreate(Event **event) const { *event = new IluvatarEvent(); }

void IluvatarGuardImpl::EventCreateWithFlags(Event **event, EventFlag flags) const {
    *event = new IluvatarEvent(flags);
}

void IluvatarGuardImpl::EventDestroy(Event *event) const {
    if (event == nullptr) {
        return;
    }
    delete event;
}

void IluvatarGuardImpl::EventRecord(Event *event, Stream *stream) const {
    ILUVATAR_CUDA_CHECK(cudaEventRecord(GetCudaEvent(event), GetCudaStream(stream)));
}

void IluvatarGuardImpl::StreamWaitEvent(Stream *stream, Event *event, uint32_t flags) const {
    ILUVATAR_CUDA_CHECK(cudaStreamWaitEvent(GetCudaStream(stream), GetCudaEvent(event), flags));
}

RuntimeStatus IluvatarGuardImpl::EventSynchronize(Event *event) const {
    cudaError_t status = cudaEventSynchronize(GetCudaEvent(event));
    if (status == cudaSuccess) {
        return RuntimeStatus::kSuccess;
    }
    if (status == cudaErrorNotReady) {
        return RuntimeStatus::kNotReady;
    }
    LOG(ERROR) << "IluvatarGuardImpl::EventSynchronize failed: " << cudaGetErrorString(status);
    return RuntimeStatus::kError;
}

RuntimeStatus IluvatarGuardImpl::EventQuery(Event *event) const {
    cudaError_t status = cudaEventQuery(GetCudaEvent(event));
    if (status == cudaSuccess) {
        return RuntimeStatus::kSuccess;
    }
    if (status == cudaErrorNotReady) {
        return RuntimeStatus::kNotReady;
    }
    LOG(ERROR) << "IluvatarGuardImpl::EventQuery failed: " << cudaGetErrorString(status);
    return RuntimeStatus::kError;
}

float IluvatarGuardImpl::EventElapsedTime(Event *start_event, Event *stop_event) const {
    float elapsed_ms = 0.0F;
    ILUVATAR_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, GetCudaEvent(start_event), GetCudaEvent(stop_event)));
    return elapsed_ms;
}

// sync
void IluvatarGuardImpl::SynchronizeDevice(Device device) const {
    CheckIluvatarDevice(device);

    const Device original_device = GetDevice();
    SetDevice(device);

    ILUVATAR_CUDA_CHECK(cudaDeviceSynchronize());

    SetDevice(original_device);
}

void IluvatarGuardImpl::SynchronizeStream(Stream *stream) const {
    ILUVATAR_CUDA_CHECK(cudaStreamSynchronize(GetCudaStream(stream)));
}

// blas
BlasHandle *IluvatarGuardImpl::GetBlasHandle(Device device) const {
    CheckIluvatarDevice(device);
    std::call_once(*g_device_handle_flags.at(device.index()), InitSingleHandle, device);
    return g_iluvatar_blas_handles.at(device.index()).get();
}

// memory
void IluvatarGuardImpl::Malloc(void **dev_ptr, size_t size) {
    if (size == 0) {
        *dev_ptr = nullptr;
        return;
    }
    CheckAllocation(cudaMalloc(dev_ptr, size), size);
}

void IluvatarGuardImpl::MallocAsync(void **dev_ptr, size_t size, Stream *stream) {
    if (size == 0) {
        *dev_ptr = nullptr;
        return;
    }
    CheckAllocation(cudaMallocAsync(dev_ptr, size, GetCudaStream(stream)), size);
}

void IluvatarGuardImpl::Free(void *dev_ptr) {
    if (dev_ptr != nullptr) {
        ILUVATAR_CUDA_CHECK(cudaFree(dev_ptr));
    }
}

void IluvatarGuardImpl::FreeAsync(void *dev_ptr, Stream *stream) {
    if (dev_ptr != nullptr) {
        ILUVATAR_CUDA_CHECK(cudaFreeAsync(dev_ptr, GetCudaStream(stream)));
    }
}

void IluvatarGuardImpl::Memcpy(void *dst, const void *src, size_t count, MemcpyKind kind) {
    ILUVATAR_CUDA_CHECK(cudaMemcpy(dst, src, count, ToCudaMemcpyKind(kind)));
}

void IluvatarGuardImpl::MemcpyAsync(void *dst, const void *src, size_t count, MemcpyKind kind, Stream *stream) {
    ILUVATAR_CUDA_CHECK(cudaMemcpyAsync(dst, src, count, ToCudaMemcpyKind(kind), GetCudaStream(stream)));
}

void IluvatarGuardImpl::ResetMemPoolHighWatermarks(Device device) const {
    CheckIluvatarDevice(device);

    const Device original_device = GetDevice();
    SetDevice(device);

    cudaMemPool_t pool = nullptr;
    ILUVATAR_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device.index()));

    // High watermarks can only be reset to zero.
    uint64_t zero = 0;
    ILUVATAR_CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero));
    ILUVATAR_CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &zero));

    SetDevice(original_device);
}

std::pair<size_t, size_t> IluvatarGuardImpl::GetMemPoolPeakMB(Device device) const {
    CheckIluvatarDevice(device);

    const Device original_device = GetDevice();
    SetDevice(device);

    cudaMemPool_t pool = nullptr;
    ILUVATAR_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, device.index()));

    uint64_t used = 0;
    ILUVATAR_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &used));

    uint64_t reserved = 0;
    ILUVATAR_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &reserved));

    SetDevice(original_device);

    return {static_cast<size_t>(used / kBytesPerMB), static_cast<size_t>(reserved / kBytesPerMB)};
}

INFINI_TRAIN_REGISTER_DEVICE_GUARD_IMPL(Device::DeviceType::kPrivateUse1, IluvatarGuardImpl)

} // namespace infini_train::core::iluvatar
