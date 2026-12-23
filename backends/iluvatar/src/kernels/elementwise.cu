#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <glog/logging.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "common/block_reduce.cuh"
#include "common/broadcast.cuh"
#include "common/common_iluvatar.h"
#include "common/kernel_helper.cuh"
#include "runtime/iluvatar_dispatch.h"
#include "runtime/iluvatar_runtime_common.h"

namespace infini_train::kernels::iluvatar {
namespace {

namespace math = common::iluvatar;
using common::iluvatar::BlockReduce;
using common::iluvatar::BroadcastIndex;
using common::iluvatar::Cast;
using common::iluvatar::CheckedNumel;
using common::iluvatar::MakeBroadcastPlan;
using common::iluvatar::ToFloat;

constexpr auto kDevice = Device::DeviceType::kPrivateUse1;
constexpr int kThreads = 256;
constexpr int kMaxBlocks = 65535;

enum class Op {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Reciprocal,
    Sin,
    Cos,
    Tanh,
    Pow,
    PowBase,
    Rsqrt,
    Exp,
    Log,
    Equals,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or
};

void CheckTensor(const std::shared_ptr<Tensor> &x) {
    CHECK(x && x->GetDevice().type() == kDevice) << "Iluvatar elementwise requires a PrivateUse1 tensor";
    CHECK(x->Dtype() == DataType::kFLOAT32 || x->Dtype() == DataType::kBFLOAT16)
        << "Iluvatar elementwise expects FP32 or BF16";
    CHECK(x->IsContiguous()) << "Iluvatar elementwise requires contiguous storage";
    CHECK_EQ(x->NumElements(), static_cast<size_t>(CheckedNumel(x->Dims())));
}

void CheckCompatible(const std::shared_ptr<Tensor> &x, const std::shared_ptr<Tensor> &other) {
    CheckTensor(other);
    CHECK(x->GetDevice() == other->GetDevice()) << "Elementwise device mismatch";
    CHECK(x->Dtype() == other->Dtype()) << "Elementwise dtype mismatch";
}

cudaStream_t GetIluvatarStream(Device device) {
    auto *stream
        = dynamic_cast<core::iluvatar::IluvatarStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device));
    CHECK_NOTNULL(stream);
    return stream->cuda_stream();
}

unsigned int Blocks(int64_t count) {
    return static_cast<unsigned int>(std::min<int64_t>((count + kThreads - 1) / kThreads, kMaxBlocks));
}

template <Op op>
__device__ float Evaluate(float x, float y) {
    switch (op) {
    case Op::Add:
        return math::Add(x, y);
    case Op::Sub:
        return math::Sub(x, y);
    case Op::Mul:
        return math::Mul(x, y);
    case Op::Div:
        return math::Div(x, y);
    case Op::Neg:
        return math::Neg(x);
    case Op::Reciprocal:
        return math::Reciprocal(x);
    case Op::Sin:
        return math::Sin(x);
    case Op::Cos:
        return math::Cos(x);
    case Op::Tanh:
        return math::Tanh(x);
    case Op::Pow:
        return math::Pow(x, y);
    case Op::PowBase:
        return math::Pow(y, x);
    case Op::Rsqrt:
        return math::Rsqrt(x);
    case Op::Exp:
        return math::Exp(x);
    case Op::Log:
        return math::Log(x);
    case Op::Equals:
        return x == y;
    case Op::Lt:
        return x < y;
    case Op::Le:
        return x <= y;
    case Op::Gt:
        return x > y;
    case Op::Ge:
        return x >= y;
    case Op::And:
        return x != 0.0F && y != 0.0F;
    case Op::Or:
        return x != 0.0F || y != 0.0F;
    }
    return 0.0F;
}

// Tanh and Exp save their forward output. The other nonlinear functions
// save the input. AddScalar, MulScalar and Neg need no saved tensor.
template <Op op>
__device__ float UnaryDerivative(float saved, float scalar) {
    switch (op) {
    case Op::Add:
        return 1.0F;
    case Op::Mul:
        return scalar;
    case Op::Neg:
        return -1.0F;
    case Op::Reciprocal:
        return math::Div(-1.0F, math::Mul(saved, saved));
    case Op::Sin:
        return math::Cos(saved);
    case Op::Cos:
        return math::Neg(math::Sin(saved));
    case Op::Tanh:
        return math::Sub(1.0F, math::Mul(saved, saved));
    case Op::Pow:
        return math::Mul(scalar, math::Pow(saved, math::Sub(scalar, 1.0F)));
    case Op::PowBase:
        return math::Mul(math::Log(scalar), math::Pow(scalar, saved));
    case Op::Rsqrt:
        return math::Div(-0.5F, math::Mul(saved, math::Sqrt(saved)));
    case Op::Exp:
        return saved;
    case Op::Log:
        return math::Reciprocal(saved);
    default:
        return 0.0F;
    }
}

template <Op op, bool Backward, typename T>
__global__ void UnaryKernel(const T *input, const T *saved, T *result, int64_t count, float scalar) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < count; i += stride) {
        const float x = ToFloat(input[i]);
        if constexpr (Backward) {
            const float factor = UnaryDerivative<op>(saved ? ToFloat(saved[i]) : 0.0F, scalar);
            result[i] = Cast<T>(math::Mul(x, factor));
        } else {
            result[i] = Cast<T>(Evaluate<op>(x, scalar));
        }
    }
}

template <Op op, bool Backward>
std::shared_ptr<Tensor> Unary(const std::shared_ptr<Tensor> &input, float scalar,
                              const std::shared_ptr<Tensor> &saved = nullptr) {
    CheckTensor(input);
    if (saved) {
        CheckCompatible(input, saved);
        CHECK(input->Dims() == saved->Dims()) << "Elementwise saved tensor shape mismatch";
    }

    const Device device = input->GetDevice();
    core::DeviceGuard guard(device);
    auto result = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
    const int64_t count = input->NumElements();
    if (count == 0) {
        return result;
    }
    const auto stream = GetIluvatarStream(device);
    const auto blocks = Blocks(count);
    core::iluvatar::DispatchIluvatarFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        input->Dtype(),
        [=]<typename T>() {
            const T *values = saved ? static_cast<const T *>(saved->DataPtr()) : nullptr;
            UnaryKernel<op, Backward><<<blocks, kThreads, 0, stream>>>(
                static_cast<const T *>(input->DataPtr()), values, static_cast<T *>(result->DataPtr()), count, scalar);
        },
        "Iluvatar unary elementwise");
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
    return result;
}

template <Op op> std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input) {
    return Unary<op, false>(input, 0.0F);
}

template <Op op>
std::shared_ptr<Tensor> UnaryBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &saved) {
    CHECK(saved);
    return Unary<op, true>(dy, 0.0F, saved);
}

template <Op op> std::shared_ptr<Tensor> ScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    return Unary<op, false>(input, scalar);
}

template <Op op, typename T>
__global__ void BinaryForwardKernel(const T *a, const T *b, T *output, int64_t count, BroadcastIndex index) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < count; i += stride) {
        int ia, ib;
        index.Inputs(static_cast<int>(i), ia, ib);
        output[i] = Cast<T>(Evaluate<op>(ToFloat(a[ia]), ToFloat(b[ib])));
    }
}

template <Op op>
std::shared_ptr<Tensor> BinaryForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    CheckTensor(a);
    CheckCompatible(a, b);
    const auto plan = MakeBroadcastPlan(a->Dims(), b->Dims());
    const Device device = a->GetDevice();
    core::DeviceGuard guard(device);
    auto output = std::make_shared<Tensor>(plan.dims, a->Dtype(), device);
    if (plan.count == 0) {
        return output;
    }
    const auto stream = GetIluvatarStream(device);
    const auto blocks = Blocks(plan.count);
    core::iluvatar::DispatchIluvatarFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        a->Dtype(),
        [&]<typename T>() {
            BinaryForwardKernel<op><<<blocks, kThreads, 0, stream>>>(
                static_cast<const T *>(a->DataPtr()), static_cast<const T *>(b->DataPtr()),
                static_cast<T *>(output->DataPtr()), plan.count, plan.index);
        },
        "Iluvatar binary forward");
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
    return output;
}

// Add and Sub receive only shapes from autograd. Their saved pointers are null.
template <Op op, typename T>
__device__ float Partial(bool left, float dy, const T *a, const T *b, int ia, int ib) {
    if constexpr (op == Op::Add) {
        return dy;
    } else if constexpr (op == Op::Sub) {
        return left ? dy : math::Neg(dy);
    } else if constexpr (op == Op::Mul) {
        return math::Mul(dy, left ? ToFloat(b[ib]) : ToFloat(a[ia]));
    } else {
        static_assert(op == Op::Div);
        const float y = ToFloat(b[ib]);
        const float factor = left ? math::Reciprocal(y) : math::Div(math::Neg(ToFloat(a[ia])), math::Mul(y, y));
        return math::Mul(dy, factor);
    }
}

// Write the one-to-one gradients in a single pass. Each result must own its
// storage: autograd may accumulate another branch into either of them.
template <Op op, typename T>
__global__ void DirectGradKernel(const T *dy, const T *a, const T *b, T *da, T *db, int64_t count,
                                 BroadcastIndex index) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < count; i += stride) {
        int ia, ib;
        index.Inputs(static_cast<int>(i), ia, ib);
        const float g = ToFloat(dy[i]);
        if (da) {
            da[i] = Cast<T>(Partial<op>(true, g, a, b, ia, ib));
        }
        if (db) {
            db[i] = Cast<T>(Partial<op>(false, g, a, b, ia, ib));
        }
    }
}

// Exactly one thread (short reductions) or one block (long reductions)
// owns a destination element. This avoids atomics and temporary expanded gradients.
template <Op op, typename T>
__global__ void ReducedGradKernel(const T *dy, const T *a, const T *b, T *dst, bool left, int count, int repeats,
                                  BroadcastIndex index, bool parallel) {
    __shared__ float scratch[kThreads];
    const int64_t first = parallel ? blockIdx.x : static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
    const int64_t stride = parallel ? gridDim.x : static_cast<int64_t>(gridDim.x) * kThreads;
    for (int64_t i = first; i < count; i += stride) {
        float sum = 0.0F;
        for (int64_t r = parallel ? threadIdx.x : 0; r < repeats; r += parallel ? kThreads : 1) {
            int out, other;
            index.Contribution(left, static_cast<int>(i), static_cast<int>(r), out, other);
            const int ia = left ? static_cast<int>(i) : other;
            const int ib = left ? other : static_cast<int>(i);
            sum += Partial<op>(left, ToFloat(dy[out]), a, b, ia, ib);
        }
        if (parallel) {
            sum = BlockReduce<false>(sum, scratch);
        }
        if (!parallel || threadIdx.x == 0) {
            dst[i] = Cast<T>(sum);
        }
    }
}

template <Op op, typename T>
void ReduceGradient(const T *dy, const T *a, const T *b, T *dst, bool left, int count,
                    const common::iluvatar::BroadcastPlan &plan, cudaStream_t stream) {
    const int repeats = plan.count / count;
    const bool parallel = repeats >= 64;
    const auto blocks = parallel ? static_cast<unsigned int>(std::min(count, kMaxBlocks)) : Blocks(count);
    ReducedGradKernel<op><<<blocks, kThreads, 0, stream>>>(dy, a, b, dst, left, count, repeats, plan.index, parallel);
    ILUVATAR_CUDA_CHECK(cudaGetLastError());
}

template <Op op>
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
BinaryBackward(const std::shared_ptr<Tensor> &dy, const std::vector<int64_t> &a_dims,
               const std::vector<int64_t> &b_dims, const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    CheckTensor(dy);
    const auto plan = MakeBroadcastPlan(a_dims, b_dims);
    CHECK(dy->Dims() == plan.dims) << "Elementwise upstream gradient shape mismatch";
    const auto device = dy->GetDevice();
    core::DeviceGuard guard(device);
    auto da = std::make_shared<Tensor>(a_dims, dy->Dtype(), device);
    auto db = std::make_shared<Tensor>(b_dims, dy->Dtype(), device);
    if (plan.count == 0) {
        // A nonempty singleton can be broadcast to an empty axis.
        if (plan.a_count) {
            da->Fill(0.0F);
        }
        if (plan.b_count) {
            db->Fill(0.0F);
        }
        return {da, db};
    }

    const auto stream = GetIluvatarStream(device);
    core::iluvatar::DispatchIluvatarFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        dy->Dtype(),
        [&]<typename T>() {
            const auto *grad = static_cast<const T *>(dy->DataPtr());
            const auto *x = a ? static_cast<const T *>(a->DataPtr()) : nullptr;
            const auto *y = b ? static_cast<const T *>(b->DataPtr()) : nullptr;
            auto *grad_a = static_cast<T *>(da->DataPtr());
            auto *grad_b = static_cast<T *>(db->DataPtr());
            const bool direct_a = plan.a_count == plan.count;
            const bool direct_b = plan.b_count == plan.count;
            if (direct_a || direct_b) {
                const auto blocks = Blocks(plan.count);
                DirectGradKernel<op><<<blocks, kThreads, 0, stream>>>(
                    grad, x, y, direct_a ? grad_a : nullptr, direct_b ? grad_b : nullptr, plan.count, plan.index);
                ILUVATAR_CUDA_CHECK(cudaGetLastError());
            }
            if (!direct_a) {
                ReduceGradient<op>(grad, x, y, grad_a, true, plan.a_count, plan, stream);
            }
            if (!direct_b) {
                ReduceGradient<op>(grad, x, y, grad_b, false, plan.b_count, plan, stream);
            }
        },
        "Iluvatar binary backward");
    return {da, db};
}

template <Op op>
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ShapeBackward(const std::shared_ptr<Tensor> &dy, const std::vector<int64_t> &a_dims,
              const std::vector<int64_t> &b_dims) {
    return BinaryBackward<op>(dy, a_dims, b_dims, nullptr, nullptr);
}

template <Op op>
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ValueBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    CHECK(dy);
    CheckCompatible(dy, a);
    CheckCompatible(dy, b);
    return BinaryBackward<op>(dy, a->Dims(), b->Dims(), a, b);
}

} // namespace

std::shared_ptr<Tensor> NegForward(std::shared_ptr<Tensor> input) {
    return UnaryForward<Op::Neg>(input);
}

std::shared_ptr<Tensor> NegBackward(std::shared_ptr<Tensor> dy) {
    return Unary<Op::Neg, true>(dy, 0.0F);
}

std::shared_ptr<Tensor> ReciprocalForward(std::shared_ptr<Tensor> input) {
    return UnaryForward<Op::Reciprocal>(input);
}

std::shared_ptr<Tensor> ReciprocalBackward(std::shared_ptr<Tensor> dy, std::shared_ptr<Tensor> input) {
    return UnaryBackward<Op::Reciprocal>(dy, input);
}

std::shared_ptr<Tensor> SinForward(std::shared_ptr<Tensor> input) {
    return UnaryForward<Op::Sin>(input);
}

std::shared_ptr<Tensor> SinBackward(std::shared_ptr<Tensor> dy, std::shared_ptr<Tensor> input) {
    return UnaryBackward<Op::Sin>(dy, input);
}

std::shared_ptr<Tensor> CosForward(std::shared_ptr<Tensor> input) {
    return UnaryForward<Op::Cos>(input);
}

std::shared_ptr<Tensor> CosBackward(std::shared_ptr<Tensor> dy, std::shared_ptr<Tensor> input) {
    return UnaryBackward<Op::Cos>(dy, input);
}

std::shared_ptr<Tensor> TanhForward(std::shared_ptr<Tensor> input) {
    return UnaryForward<Op::Tanh>(input);
}

std::shared_ptr<Tensor> TanhBackward(std::shared_ptr<Tensor> dy, std::shared_ptr<Tensor> output) {
    return UnaryBackward<Op::Tanh>(dy, output);
}

std::shared_ptr<Tensor> PowForward(std::shared_ptr<Tensor> input, float scalar, bool scalar_is_base) {
    return scalar_is_base ? Unary<Op::PowBase, false>(input, scalar) : Unary<Op::Pow, false>(input, scalar);
}

std::shared_ptr<Tensor> PowBackward(std::shared_ptr<Tensor> dy, std::shared_ptr<Tensor> input, float scalar,
                                    bool scalar_is_base) {
    CHECK(input);
    return scalar_is_base ? Unary<Op::PowBase, true>(dy, scalar, input) : Unary<Op::Pow, true>(dy, scalar, input);
}

std::shared_ptr<Tensor> RsqrtForward(std::shared_ptr<Tensor> input) {
    return UnaryForward<Op::Rsqrt>(input);
}

std::shared_ptr<Tensor> RsqrtBackward(std::shared_ptr<Tensor> dy, std::shared_ptr<Tensor> input) {
    return UnaryBackward<Op::Rsqrt>(dy, input);
}

std::shared_ptr<Tensor> ExpForward(std::shared_ptr<Tensor> input) {
    return UnaryForward<Op::Exp>(input);
}

std::shared_ptr<Tensor> ExpBackward(std::shared_ptr<Tensor> dy, std::shared_ptr<Tensor> output) {
    return UnaryBackward<Op::Exp>(dy, output);
}

std::shared_ptr<Tensor> LogForward(std::shared_ptr<Tensor> input) {
    return UnaryForward<Op::Log>(input);
}

std::shared_ptr<Tensor> LogBackward(std::shared_ptr<Tensor> dy, std::shared_ptr<Tensor> input) {
    return UnaryBackward<Op::Log>(dy, input);
}

std::shared_ptr<Tensor> AddScalarForward(std::shared_ptr<Tensor> input, float scalar) {
    return ScalarForward<Op::Add>(input, scalar);
}

std::shared_ptr<Tensor> AddScalarBackward(std::shared_ptr<Tensor> dy) {
    return Unary<Op::Add, true>(dy, 0.0F);
}

std::shared_ptr<Tensor> MulScalarForward(std::shared_ptr<Tensor> input, float scalar) {
    return ScalarForward<Op::Mul>(input, scalar);
}

std::shared_ptr<Tensor> MulScalarBackward(std::shared_ptr<Tensor> dy, float scalar) {
    return Unary<Op::Mul, true>(dy, scalar);
}

std::shared_ptr<Tensor> AddForward(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return BinaryForward<Op::Add>(a, b);
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
AddBackward(std::shared_ptr<Tensor> dy, std::vector<int64_t> a_dims, std::vector<int64_t> b_dims) {
    return ShapeBackward<Op::Add>(dy, a_dims, b_dims);
}

std::shared_ptr<Tensor> SubForward(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return BinaryForward<Op::Sub>(a, b);
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
SubBackward(std::shared_ptr<Tensor> dy, std::vector<int64_t> a_dims, std::vector<int64_t> b_dims) {
    return ShapeBackward<Op::Sub>(dy, a_dims, b_dims);
}

std::shared_ptr<Tensor> MulForward(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return BinaryForward<Op::Mul>(a, b);
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
MulBackward(std::shared_ptr<Tensor> dy, std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return ValueBackward<Op::Mul>(dy, a, b);
}

std::shared_ptr<Tensor> DivForward(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return BinaryForward<Op::Div>(a, b);
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
DivBackward(std::shared_ptr<Tensor> dy, std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return ValueBackward<Op::Div>(dy, a, b);
}

std::shared_ptr<Tensor> EqualsForward(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return BinaryForward<Op::Equals>(a, b);
}

std::shared_ptr<Tensor> LtForward(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return BinaryForward<Op::Lt>(a, b);
}

std::shared_ptr<Tensor> LeForward(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return BinaryForward<Op::Le>(a, b);
}

std::shared_ptr<Tensor> GtForward(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return BinaryForward<Op::Gt>(a, b);
}

std::shared_ptr<Tensor> GeForward(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return BinaryForward<Op::Ge>(a, b);
}

std::shared_ptr<Tensor> AndForward(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return BinaryForward<Op::And>(a, b);
}

std::shared_ptr<Tensor> OrForward(std::shared_ptr<Tensor> a, std::shared_ptr<Tensor> b) {
    return BinaryForward<Op::Or>(a, b);
}

std::shared_ptr<Tensor> EqualsScalarForward(std::shared_ptr<Tensor> input, float scalar) {
    return ScalarForward<Op::Equals>(input, scalar);
}

std::shared_ptr<Tensor> LtScalarForward(std::shared_ptr<Tensor> input, float scalar) {
    return ScalarForward<Op::Lt>(input, scalar);
}

std::shared_ptr<Tensor> LeScalarForward(std::shared_ptr<Tensor> input, float scalar) {
    return ScalarForward<Op::Le>(input, scalar);
}

std::shared_ptr<Tensor> GtScalarForward(std::shared_ptr<Tensor> input, float scalar) {
    return ScalarForward<Op::Gt>(input, scalar);
}

std::shared_ptr<Tensor> GeScalarForward(std::shared_ptr<Tensor> input, float scalar) {
    return ScalarForward<Op::Ge>(input, scalar);
}

REGISTER_KERNEL(kDevice, NegForward, infini_train::kernels::iluvatar::NegForward)
REGISTER_KERNEL(kDevice, NegBackward, infini_train::kernels::iluvatar::NegBackward)
REGISTER_KERNEL(kDevice, ReciprocalForward, infini_train::kernels::iluvatar::ReciprocalForward)
REGISTER_KERNEL(kDevice, ReciprocalBackward, infini_train::kernels::iluvatar::ReciprocalBackward)
REGISTER_KERNEL(kDevice, SinForward, infini_train::kernels::iluvatar::SinForward)
REGISTER_KERNEL(kDevice, SinBackward, infini_train::kernels::iluvatar::SinBackward)
REGISTER_KERNEL(kDevice, CosForward, infini_train::kernels::iluvatar::CosForward)
REGISTER_KERNEL(kDevice, CosBackward, infini_train::kernels::iluvatar::CosBackward)
REGISTER_KERNEL(kDevice, TanhForward, infini_train::kernels::iluvatar::TanhForward)
REGISTER_KERNEL(kDevice, TanhBackward, infini_train::kernels::iluvatar::TanhBackward)
REGISTER_KERNEL(kDevice, PowForward, infini_train::kernels::iluvatar::PowForward)
REGISTER_KERNEL(kDevice, PowBackward, infini_train::kernels::iluvatar::PowBackward)
REGISTER_KERNEL(kDevice, RsqrtForward, infini_train::kernels::iluvatar::RsqrtForward)
REGISTER_KERNEL(kDevice, RsqrtBackward, infini_train::kernels::iluvatar::RsqrtBackward)
REGISTER_KERNEL(kDevice, ExpForward, infini_train::kernels::iluvatar::ExpForward)
REGISTER_KERNEL(kDevice, ExpBackward, infini_train::kernels::iluvatar::ExpBackward)
REGISTER_KERNEL(kDevice, LogForward, infini_train::kernels::iluvatar::LogForward)
REGISTER_KERNEL(kDevice, LogBackward, infini_train::kernels::iluvatar::LogBackward)
REGISTER_KERNEL(kDevice, AddScalarForward, infini_train::kernels::iluvatar::AddScalarForward)
REGISTER_KERNEL(kDevice, AddScalarBackward, infini_train::kernels::iluvatar::AddScalarBackward)
REGISTER_KERNEL(kDevice, MulScalarForward, infini_train::kernels::iluvatar::MulScalarForward)
REGISTER_KERNEL(kDevice, MulScalarBackward, infini_train::kernels::iluvatar::MulScalarBackward)
REGISTER_KERNEL(kDevice, AddForward, infini_train::kernels::iluvatar::AddForward)
REGISTER_KERNEL(kDevice, AddBackward, infini_train::kernels::iluvatar::AddBackward)
REGISTER_KERNEL(kDevice, SubForward, infini_train::kernels::iluvatar::SubForward)
REGISTER_KERNEL(kDevice, SubBackward, infini_train::kernels::iluvatar::SubBackward)
REGISTER_KERNEL(kDevice, MulForward, infini_train::kernels::iluvatar::MulForward)
REGISTER_KERNEL(kDevice, MulBackward, infini_train::kernels::iluvatar::MulBackward)
REGISTER_KERNEL(kDevice, DivForward, infini_train::kernels::iluvatar::DivForward)
REGISTER_KERNEL(kDevice, DivBackward, infini_train::kernels::iluvatar::DivBackward)
REGISTER_KERNEL(kDevice, EqualsForward, infini_train::kernels::iluvatar::EqualsForward)
REGISTER_KERNEL(kDevice, LtForward, infini_train::kernels::iluvatar::LtForward)
REGISTER_KERNEL(kDevice, LeForward, infini_train::kernels::iluvatar::LeForward)
REGISTER_KERNEL(kDevice, GtForward, infini_train::kernels::iluvatar::GtForward)
REGISTER_KERNEL(kDevice, GeForward, infini_train::kernels::iluvatar::GeForward)
REGISTER_KERNEL(kDevice, AndForward, infini_train::kernels::iluvatar::AndForward)
REGISTER_KERNEL(kDevice, OrForward, infini_train::kernels::iluvatar::OrForward)
REGISTER_KERNEL(kDevice, EqualsScalarForward, infini_train::kernels::iluvatar::EqualsScalarForward)
REGISTER_KERNEL(kDevice, LtScalarForward, infini_train::kernels::iluvatar::LtScalarForward)
REGISTER_KERNEL(kDevice, LeScalarForward, infini_train::kernels::iluvatar::LeScalarForward)
REGISTER_KERNEL(kDevice, GtScalarForward, infini_train::kernels::iluvatar::GtScalarForward)
REGISTER_KERNEL(kDevice, GeScalarForward, infini_train::kernels::iluvatar::GeScalarForward)

} // namespace infini_train::kernels::iluvatar
