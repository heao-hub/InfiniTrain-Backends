#pragma once

#include <cmath>
#include <type_traits>
#include <utility>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

// CoreX half and BF16 operands are widened before arithmetic. For compound expressions, pass
// FP32 intermediates to the helpers and cast only when storing the result.
namespace detail {
template <typename T> __device__ __forceinline__ auto Widen(const T &x) {
    if constexpr (std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16>) {
        return ToFloat(x);
    } else {
        return x;
    }
}
} // namespace detail

template <typename T> __device__ __forceinline__ T Neg(const T &x) { 
    return Cast<T>(-detail::Widen(x)); 
}

template <typename T> __device__ __forceinline__ T Reciprocal(const T &x) { 
    return Cast<T>(1 / detail::Widen(x)); 
}

template <typename T> __device__ __forceinline__ T Sin(const T &x) {
    if constexpr (std::is_same_v<T, double>) {
        return ::sin(x);
    } else {
        return Cast<T>(sinf(ToFloat(x)));
    }
}

template <typename T> __device__ __forceinline__ T Cos(const T &x) {
    if constexpr (std::is_same_v<T, double>) {
        return ::cos(x);
    } else {
        return Cast<T>(cosf(ToFloat(x)));
    }
}

template <typename T> __device__ __forceinline__ T Tanh(const T &x) {
    if constexpr (std::is_same_v<T, double>) {
        return ::tanh(x);
    } else {
        return Cast<T>(tanhf(ToFloat(x)));
    }
}

template <typename T> __device__ __forceinline__ T Pow(const T &x, const T &exponent) {
    if constexpr (std::is_same_v<T, double>) {
        return ::pow(x, exponent);
    } else {
        return Cast<T>(powf(ToFloat(x), ToFloat(exponent)));
    }
}

template <typename T> __device__ __forceinline__ T Sqrt(const T &x) {
    if constexpr (std::is_same_v<T, double>) {
        return ::sqrt(x);
    } else {
        return Cast<T>(sqrtf(ToFloat(x)));
    }
}

template <typename T> __device__ __forceinline__ T Rsqrt(const T &x) {
    return Cast<T>(Reciprocal(Sqrt(detail::Widen(x))));
}

template <typename T> __device__ __forceinline__ T Exp(const T &x) {
    if constexpr (std::is_same_v<T, double>) {
        return ::exp(x);
    } else {
        return Cast<T>(expf(ToFloat(x)));
    }
}

template <typename T> __device__ __forceinline__ T Log(const T &x) {
    if constexpr (std::is_same_v<T, double>) {
        return ::log(x);
    } else {
        return Cast<T>(logf(ToFloat(x)));
    }
}

template <typename T> __device__ __forceinline__ T Add(const T &a, const T &b) {
    return Cast<T>(detail::Widen(a) + detail::Widen(b));
}

template <typename T> __device__ __forceinline__ T Sub(const T &a, const T &b) {
    return Cast<T>(detail::Widen(a) - detail::Widen(b));
}

template <typename T> __device__ __forceinline__ T Mul(const T &a, const T &b) {
    return Cast<T>(detail::Widen(a) * detail::Widen(b));
}

template <typename T> __device__ __forceinline__ T Div(const T &a, const T &b) {
    return Cast<T>(detail::Widen(a) / detail::Widen(b));
}

template <typename T> __device__ __forceinline__ T Sigmoid(const T &x) {
    const auto value = detail::Widen(x);
    return Cast<T>(1.0F / (1.0F + Exp(-value)));
}

template <typename T> __device__ __forceinline__ T Max(const T &a, const T &b) {
    if constexpr (std::is_integral_v<T>) {
        return a < b ? b : a;
    } else if constexpr (std::is_same_v<T, double>) {
        return ::fmax(a, b);
    } else {
        return Cast<T>(fmaxf(ToFloat(a), ToFloat(b)));
    }
}

template <typename T> __device__ __forceinline__ T Min(const T &a, const T &b) {
    if constexpr (std::is_integral_v<T>) {
        return a < b ? a : b;
    } else if constexpr (std::is_same_v<T, double>) {
        return ::fmin(a, b);
    } else {
        return Cast<T>(fminf(ToFloat(a), ToFloat(b)));
    }
}

template <typename T> __device__ __forceinline__ T Fma(const T &x, const T &y, const T &z) {
    if constexpr (std::is_same_v<T, double>) {
        return ::fma(x, y, z);
    } else {
        return Cast<T>(fmaf(ToFloat(x), ToFloat(y), ToFloat(z)));
    }
}

} // namespace infini_train::common::iluvatar
