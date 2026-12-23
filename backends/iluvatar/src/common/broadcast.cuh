#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <cuda_runtime.h>
#include <glog/logging.h>

namespace infini_train::common::iluvatar {

// c90338c computes Tensor::NumElements with an int accumulator. Reject a
// product that would wrap in the tensor constructor before allocating output.
inline int CheckedNumel(const std::vector<int64_t> &dims) {
    int64_t count = 1;
    for (const int64_t extent : dims) {
        CHECK_GE(extent, 0);
        if (extent != 0) {
            CHECK_LE(count, std::numeric_limits<int>::max() / extent) << "Tensor exceeds the framework element limit";
        }
        count *= extent;
    }
    return static_cast<int>(count);
}

// Passed by value to the device. Axes are ordered innermost first. Unit
// axes are omitted, so every stored axis consumes at least one index bit.
struct BroadcastIndex {
    struct Axis {
        int extent;
        int a_stride;
        int b_stride;
    };
    Axis axes[std::numeric_limits<int>::digits];
    int rank;

    __device__ void Inputs(int output, int &a, int &b) const {
        if (rank == 0) {
            a = b = output;
            return;
        }
        a = b = 0;
        for (int i = 0; i < rank; ++i) {
            const Axis &axis = axes[i];
            const int coord = output % axis.extent;
            output /= axis.extent;
            a += coord * axis.a_stride;
            b += coord * axis.b_stride;
        }
    }

    // Invert broadcasting for a single gradient element. Non-broadcast
    // coordinates come from the input index, expanded coordinates from repeat.
    __device__ void Contribution(bool left, int input, int repeat, int &output, int &other) const {
        int stride = 1;
        output = other = 0;
        for (int i = 0; i < rank; ++i) {
            const Axis &axis = axes[i];
            const bool expanded = (left ? axis.a_stride : axis.b_stride) == 0;
            int &source = expanded ? repeat : input;
            const int coord = source % axis.extent;
            source /= axis.extent;
            output += coord * stride;
            other += coord * (left ? axis.b_stride : axis.a_stride);
            stride *= axis.extent;
        }
    }
};

struct BroadcastPlan {
    std::vector<int64_t> dims;
    BroadcastIndex index{};
    int count;
    int a_count;
    int b_count;
};

inline BroadcastPlan MakeBroadcastPlan(const std::vector<int64_t> &a, const std::vector<int64_t> &b) {
    BroadcastPlan plan{};
    plan.a_count = CheckedNumel(a);
    plan.b_count = CheckedNumel(b);
    const size_t rank = std::max(a.size(), b.size());
    plan.dims.resize(rank);
    const auto extent = [rank](const std::vector<int64_t> &dims, size_t i) -> int64_t {
        const size_t padding = rank - dims.size();
        return i < padding ? 1 : dims[i - padding];
    };
    for (size_t i = 0; i < rank; ++i) {
        const int64_t x = extent(a, i);
        const int64_t y = extent(b, i);
        CHECK(x == y || x == 1 || y == 1)
            << "Incompatible broadcast extents at axis " << i << ": " << x << " and " << y;
        plan.dims[i] = x == 1 ? y : x; // 0 broadcast with 1 stays empty.
    }
    plan.count = CheckedNumel(plan.dims);
    if (plan.count == 0 || (plan.count == plan.a_count && plan.count == plan.b_count)) {
        return plan;
    }

    int a_stride = 1;
    int b_stride = 1;
    auto &index = plan.index;
    for (size_t i = rank; i-- > 0;) {
        if (plan.dims[i] == 1) {
            continue;
        }
        const int x = static_cast<int>(extent(a, i));
        const int y = static_cast<int>(extent(b, i));
        // Coalesce adjacent axes with the same broadcast pattern. For
        // [B,T,C] + [C] this leaves only the channel and batch-token axes.
        if (index.rank > 0 && (index.axes[index.rank - 1].a_stride == 0) == (x == 1)
            && (index.axes[index.rank - 1].b_stride == 0) == (y == 1)) {
            index.axes[index.rank - 1].extent *= static_cast<int>(plan.dims[i]);
        } else {
            index.axes[index.rank++] = {static_cast<int>(plan.dims[i]), x == 1 ? 0 : a_stride, y == 1 ? 0 : b_stride};
        }
        a_stride *= x;
        b_stride *= y;
    }
    return plan;
}

} // namespace infini_train::common::iluvatar
