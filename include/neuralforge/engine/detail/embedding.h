#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

#include <neuralforge/core/precision.h>

namespace neuralforge::detail {

// first 和 next 串起同一 ID 的所有位置，next.size() 表示结束。每行仅由一个任务写入。
template<TrainingValue T>
void embedding_gradient_row(std::span<T> row, std::span<const T> dy, std::size_t first, std::span<const std::size_t> next) noexcept {
    if (first == next.size()) {
        std::ranges::fill(row, T{});
        return;
    }
    if (next[first] == next.size()) {
        std::copy_n(dy.data() + first * row.size(), row.size(), row.data());
        return;
    }
    // 按特征分块，在累加类型中完成归约。即使权重为 f16，每个结果也只舍入一次。
    constexpr std::size_t width = 64;
    for (std::size_t base = 0; base < row.size(); base += width) {
        const auto count = std::min(width, row.size() - base);
        std::array<accumulator_t<T>, width> sum{};
        for (auto i = first; i != next.size(); i = next[i]) {
            const auto* src = dy.data() + i * row.size() + base;
            for (std::size_t j = 0; j < count; ++j) {
                sum[j] += static_cast<accumulator_t<T>>(src[j]);
            }
        }
        for (std::size_t j = 0; j < count; ++j) {
            row[base + j] = static_cast<T>(sum[j]);
        }
    }
}

} // namespace neuralforge::detail
