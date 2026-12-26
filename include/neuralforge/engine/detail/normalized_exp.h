#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

#include <neuralforge/core/precision.h>

namespace neuralforge::detail {

// Kahan 补偿求和，避免大量小概率累加时丢失有效位。无穷大损失继续按 IEEE 规则传播。
template<std::floating_point Wide>
void add_compensated(Wide value, Wide& sum, Wide& correction) noexcept {
    const Wide adjusted = value - correction;
    const Wide next = sum + adjusted;
    correction = std::isfinite(next) ? (next - sum) - adjusted : 0;
    sum = next;
}

// 单独保留一个最大项，其平移后的指数为 1。其余项之和即使远小于 1 也不会丢失。
template<std::floating_point Wide>
struct ExpColumn {
    std::size_t peak;
    Wide maximum;
    Wide tail;
};

// 调用方保证 rows > 0。工作区可存放 p 或 sqrt(p)，只求对数归一化因子时无需分配。
template<std::floating_point Wide, bool RootProbability = false, typename Read>
[[nodiscard]] ExpColumn<Wide> shifted_exp_column(const Read& at, std::size_t col, std::size_t rows, std::span<Wide> workspace = {}) {
    using Acc = accumulator_t<decltype(at(0, col))>;
    ExpColumn<Wide> stats{0, static_cast<Acc>(at(0, col)), 0};
    for (std::size_t row = 1; row < rows; ++row) {
        const Wide x = static_cast<Acc>(at(row, col));
        if (x > stats.maximum) {
            stats.maximum = x;
            stats.peak = row;
        }
    }
    // 最大值非有限时保留 exp(max - max) 的 NaN 语义。
    if (!std::isfinite(stats.maximum)) {
        stats.tail = std::numeric_limits<Wide>::quiet_NaN();
    }
    Wide correction{};
    for (std::size_t row = 0; row < rows; ++row) {
        const Wide shifted = static_cast<Acc>(at(row, col)) - stats.maximum;
        const Wide e = std::exp(RootProbability ? shifted / 2 : shifted);
        if (row != stats.peak) {
            add_compensated(RootProbability ? e * e : e, stats.tail, correction);
        }
        if (!workspace.empty()) {
            workspace[row] = e;
        }
    }
    const Wide denominator = RootProbability ? std::sqrt(1 + stats.tail) : 1 + stats.tail;
    for (auto& value : workspace) {
        value /= denominator;
    }
    return stats;
}

template<std::floating_point Wide, typename Reader>
void apply_normalized_exp_gradient(std::span<Wide> roots, const Reader& dy_at, std::size_t col, std::size_t peak) {
    using T = std::remove_cvref_t<decltype(dy_at(0, col))>;
    using Acc = accumulator_t<T>;
    // 两次减法的中间值可能超过输出范围。仅在必要时按 2 的幂缩放。
    Wide scale = 1;
    if constexpr (std::same_as<T, Wide>) {
        for (std::size_t row = 0; row < roots.size(); ++row) {
            if (std::abs(dy_at(row, col)) > std::numeric_limits<Wide>::max() / 4) {
                scale = 0.25;
                break;
            }
        }
    }
    // 整列 dy 减去同一常数不改变梯度。以最大概率项为基准，避免 p 接近 1 时相减丢失梯度。
    const Wide origin = scale * static_cast<Acc>(dy_at(peak, col));
    const auto centered = [&](std::size_t row) {
        return scale * static_cast<Acc>(dy_at(row, col)) - origin;
    };
    // 先乘上游梯度，再乘第二个 sqrt(p)，避免微小的 p 在乘法前下溢。
    Wide dot{};
    Wide correction{};
    for (std::size_t row = 0; row < roots.size(); ++row) {
        const Wide root = roots[row];
        add_compensated(root * (root * centered(row)), dot, correction);
    }
    for (std::size_t row = 0; row < roots.size(); ++row) {
        const Wide root = roots[row];
        roots[row] = root * (root * (centered(row) - dot)) / scale;
    }
}

} // namespace neuralforge::detail
