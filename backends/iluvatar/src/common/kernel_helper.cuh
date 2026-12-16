#pragma once

#include <type_traits>
#include <utility>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace infini_train::common::iluvatar {

// Widens a value to float. Half and bf16 use the CoreX conversion intrinsics so
// that every source type has a single, well-defined conversion path.
template <typename SRC> __host__ __device__ float ToFloat(SRC &&x) {
    using SrcT = std::remove_cv_t<std::remove_reference_t<SRC>>;
    if constexpr (std::is_same_v<SrcT, __half>) {
        return __half2float(x);
    } else if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
        return __bfloat162float(x);
    } else {
        return static_cast<float>(x);
    }
}

// Converts between scalar types, routing all half/bf16 values through float.
template <typename DST, typename SRC> __host__ __device__ DST Cast(SRC &&x) {
    static_assert(!std::is_reference_v<DST>, "Cast cannot return reference types");

    using SrcT = std::remove_cv_t<std::remove_reference_t<SRC>>;
    using DstT = std::remove_cv_t<std::remove_reference_t<DST>>;

    if constexpr (std::is_same_v<DstT, __half>) {
        return __float2half(ToFloat(std::forward<SRC>(x)));
    } else if constexpr (std::is_same_v<DstT, __nv_bfloat16>) {
        return __float2bfloat16(ToFloat(std::forward<SRC>(x)));
    } else if constexpr (std::is_same_v<SrcT, __half> || std::is_same_v<SrcT, __nv_bfloat16>) {
        return static_cast<DST>(ToFloat(std::forward<SRC>(x)));
    } else {
        return static_cast<DST>(std::forward<SRC>(x));
    }
}

} // namespace infini_train::common::iluvatar
