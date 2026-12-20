#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/detail/normalized_exp.h>

namespace neuralforge::detail {

// 调用方已验证形状、目标分布和除数。普通项求和后再平均，过大的项单独缩放。
template<typename ScoreReader, typename TargetReader>
[[nodiscard]] auto negative_log_softmax_sum(const ScoreReader& x_at, const TargetReader& y_at, std::span<const std::size_t> dims, std::size_t divisor) {
    using Acc = accumulator_t<decltype(x_at(0, 0))>;
    using Target = std::remove_cvref_t<decltype(y_at(0, 0))>;
    using Wide = std::common_type_t<double, Acc>;
    const Wide n = static_cast<Wide>(divisor);
    constexpr Wide max_value = std::numeric_limits<Wide>::max();
    const Wide limit = (max_value / 2) / static_cast<Wide>(dims[0]) / static_cast<Wide>(dims[1]);
    Wide loss{};
    Wide correction{};
    Wide scaled_loss{};
    Wide scaled_correction{};
    for (std::size_t col = 0; col < dims[1]; ++col) {
        const auto stats = shifted_exp_column<Wide>(x_at, col, dims[0]);
        const Wide log_sum = std::log1p(stats.tail);
        if (std::isnan(log_sum)) {
            return static_cast<Acc>(log_sum);
        }
        const auto accumulate = [&](std::size_t row, Wide weight) {
            // 零权重跳过 -inf 类别。先作差再加 log_sum，避免极大同值输入抵消对数项。
            if (weight == 0) {
                return;
            }
            const Wide x = static_cast<Acc>(x_at(row, col));
            const Wide gap = stats.maximum - x;
            // 先加权再判断是否需要缩放。极大差值也可能只对应一个很小的有限损失。
            // 若差值本身溢出，分别对原得分加权，再做减法。
            const Wide weighted = std::isinf(gap) ? stats.maximum * weight - x * weight : gap * weight;
            if (weighted > limit) {
                const Wide scaled = std::isinf(weighted)
                    ? (stats.maximum / max_value - x / max_value) * weight
                    : weighted / max_value;
                add_compensated(scaled, scaled_loss, scaled_correction);
                add_compensated(log_sum * weight, loss, correction);
            } else {
                add_compensated(weighted + log_sum * weight, loss, correction);
            }
        };
        if constexpr (std::integral<Target>) {
            accumulate(static_cast<std::size_t>(y_at(0, col)), 1);
        } else {
            for (std::size_t row = 0; row < dims[0]; ++row) {
                accumulate(row, static_cast<Acc>(y_at(row, col)));
            }
        }
    }
    return static_cast<Acc>(loss / n + (scaled_loss / n) * max_value);
}

// 对未舍入的概率就地计算梯度。整数标签只需读取第 0 行。
template<std::floating_point Wide, typename Read>
void apply_target_difference(std::span<Wide> p, const ExpColumn<Wide>& stats, const Read& target, std::size_t divisor) {
    using Target = std::remove_cvref_t<decltype(target(0))>;
    using Acc = accumulator_t<Target>;
    const Wide n = static_cast<Wide>(divisor);
    const auto weight = [&](std::size_t row) -> Wide {
        if constexpr (std::integral<Target>) {
            return row == static_cast<std::size_t>(target(0)) ? 1 : 0;
        } else {
            return static_cast<Acc>(target(row));
        }
    };
    const Wide peak_weight = weight(stats.peak);
    Wide other_weight{};
    if constexpr (std::integral<Target>) {
        other_weight = 1 - peak_weight;
    } else {
        Wide correction{};
        for (std::size_t row = 0; row < p.size(); ++row) {
            if (row != stats.peak) {
                add_compensated(weight(row), other_weight, correction);
            }
        }
    }
    const Wide total = peak_weight + other_weight;
    for (std::size_t row = 0; row < p.size(); ++row) {
        p[row] = (p[row] * total - weight(row)) / n;
    }
    // 最大项单独求差，避免其概率舍入为 1 时丢失微小梯度。
    p[stats.peak] = (other_weight - peak_weight * stats.tail) / (1 + stats.tail) / n;
}

} // namespace neuralforge::detail
