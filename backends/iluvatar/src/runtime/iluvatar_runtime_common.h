#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "infini_train/include/core/runtime/runtime_common.h"

namespace infini_train::core {
class Stream;
}

namespace infini_train::core::iluvatar {

class IluvatarEvent final : public Event {
public:
    explicit IluvatarEvent(EventFlag flags = EventFlag::kDefault);
    ~IluvatarEvent() override;

    cudaEvent_t cuda_event() const;

private:
    cudaEvent_t event_ = nullptr;
};

class IluvatarStream : public Stream {
public:
    IluvatarStream();
    explicit IluvatarStream(int priority);

    // The wrapper destructor avoids runtime calls because global destruction
    // may outlive the device runtime. Explicitly owned streams are released
    // through DeviceGuardImpl::DestroyStream while the runtime is alive.
    ~IluvatarStream() override;

    cudaStream_t cuda_stream() const;

private:
    cudaStream_t stream_ = nullptr;
};

class IluvatarBlasHandle final : public BlasHandle {
public:
    explicit IluvatarBlasHandle(Stream *stream);

    // Leaked intentionally for the same reason as IluvatarStream.
    ~IluvatarBlasHandle() override;

    cublasHandle_t cublas_handle() const;

private:
    cublasHandle_t cublas_handle_ = nullptr;
};

} // namespace infini_train::core::iluvatar
