#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <cuda_runtime.h>
#include <glog/logging.h>

namespace infini_train::common::iluvatar {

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

struct BroadcastIndex {
    struct Axis {
        int extent;     // 记录该维有几个元素
        int a_stride; 
        int b_stride;
    };

    Axis axes[std::numeric_limits<int>::digits];
    int rank;   // 记录广播后共有几维

    __device__ void Inputs(int output, int &a, int &b) const {
        // 通过输出索引计算出在a、b中的索引
        if (rank == 0) {
            a = b = output;
            return ;
        }

        a = b = 0;
        for (int i = 0; i < rank; ++i) {
            const int coord = output % axes[i].extent;
            output /= axes[i].extent;
            a += coord * axes[i].a_stride;
            b += coord * axes[i].b_stride; 
        }
    }

    __device__ void Contribution(bool left, int input, int repeat, int &output, int &other) const {
        int stride = 1;
        output = other = 0;
        for(int i = 0;i < rank; i++) {
            const Axis &axis = axes[i];
            bool expanded = (left ? axis.a_stride : axis.b_stride) == 0;
            int &source = expanded ? repeat : input;
            const int crood = source % axis.extent;
            source /= axis.extent;
            output += (crood * stride);
            other += (crood * (left ? axis.b_stride : axis.a_stride));
            stride *= axis.extent;
        }
    }
};

struct BroadcastPlan {
    std::vector<int64_t> dims;
    BroadcastIndex index{};
    int count;      // 记录元素总数量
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

    for (size_t i = 0;i < rank; i++) {
        const int64_t x = extent(a, i);
        const int64_t y = extent(b, i);
        CHECK(x == y || x == 1 || y == 1)<< "Incompatible broadcast extents at axis " << i << ": " << x << " and " << y;
        plan.dims[i] = x == 1 ? y : x;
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

        // 如果当前维和前一维的广播方式相同，那么可以将两维合并
        if (index.rank > 0 
            && ((index.axes[index.rank - 1].a_stride == 0) == (x == 1)) 
            && ((index.axes[index.rank - 1].b_stride == 0) == (y == 1))) {
                index.axes[index.rank - 1].extent *= static_cast<int>(plan.dims[i]);
        } else {
            index.axes[index.rank++] = {static_cast<int>(plan.dims[i]), 
                                        x == 1 ? 0 : a_stride, 
                                        y == 1 ? 0 : b_stride};
        }
        a_stride *= x;
        b_stride *= y;
    }
    return plan;
}


} // namespace infini_train::common::iluvatar