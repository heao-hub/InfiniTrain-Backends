#include "runtime/iluvatar_runtime_common.h"

#include "common/common_iluvatar.h"

namespace infini_train::core::iluvatar {
namespace {

unsigned int ToCudaEventFlags(EventFlag flags) {
    switch (flags) {
    case EventFlag::kDefault:
        return cudaEventDefault;
    case EventFlag::kBlockingSync:
        return cudaEventBlockingSync;
    case EventFlag::kDisableTiming:
        return cudaEventDisableTiming;
    case EventFlag::kInterprocess:
        // Interprocess events must also disable timing.
        return cudaEventInterprocess | cudaEventDisableTiming;
    default:
        LOG(FATAL) << "Unsupported EventFlag value: " << static_cast<uint32_t>(flags);
    }
    return cudaEventDefault;
}

} // namespace

IluvatarEvent::IluvatarEvent(EventFlag flags) {
    ILUVATAR_CUDA_CHECK(cudaEventCreateWithFlags(&event_, ToCudaEventFlags(flags)));
}

IluvatarEvent::~IluvatarEvent() {
    if (event_ != nullptr) {
        ILUVATAR_CUDA_CHECK(cudaEventDestroy(event_));
    }
}

cudaEvent_t IluvatarEvent::cuda_event() const { return event_; }

IluvatarStream::IluvatarStream() { ILUVATAR_CUDA_CHECK(cudaStreamCreate(&stream_)); }

IluvatarStream::IluvatarStream(int priority) {
    ILUVATAR_CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, priority));
}

IluvatarStream::~IluvatarStream() {
    // Do nothing; see the declaration.
}

cudaStream_t IluvatarStream::cuda_stream() const { return stream_; }

IluvatarBlasHandle::IluvatarBlasHandle(Stream *stream) {
    auto *iluvatar_stream = dynamic_cast<IluvatarStream *>(stream);
    CHECK_NOTNULL(iluvatar_stream);
    ILUVATAR_CUBLAS_CHECK(cublasCreate(&cublas_handle_));
    ILUVATAR_CUBLAS_CHECK(cublasSetStream(cublas_handle_, iluvatar_stream->cuda_stream()));
}

IluvatarBlasHandle::~IluvatarBlasHandle() {
    // Do nothing; see the declaration.
}

cublasHandle_t IluvatarBlasHandle::cublas_handle() const { return cublas_handle_; }

} // namespace infini_train::core::iluvatar
