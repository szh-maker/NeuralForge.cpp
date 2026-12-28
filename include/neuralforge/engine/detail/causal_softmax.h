#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/detail/normalized_exp.h>

namespace neuralforge::detail {

// output 仅覆盖当前查询可见的非空前缀。先平移再缩放，避免有限的相同大得分同时溢出。
template<TrainingValue T, typename Read>
void causal_softmax_row(const Read& at, std::size_t query, accumulator_t<T> scale, std::span<T> output) noexcept {
    using Acc = accumulator_t<T>;
    using Wide = std::common_type_t<double, Acc>;
    const auto score = [&](std::size_t key) -> Wide { return static_cast<Acc>(at(query, key)); };
    Wide maximum = score(0);
    for (std::size_t key = 1; key < output.size(); ++key) {
        maximum = std::max(maximum, score(key));
    }
    const auto exponential = [&](std::size_t key) {
        const Wide x = score(key);
        const Wide gap = x - maximum;
        // 异号极值的差可能溢出，而缩放后的差仍可表示。
        if constexpr (std::same_as<T, Wide>) {
            if (scale < 1 && std::isinf(gap)) {
                return std::exp(x * scale - maximum * scale);
            }
        }
        return std::exp(gap * scale);
    };

    Wide sum{};
    Wide correction{};
    for (std::size_t key = 0; key < output.size(); ++key) {
        const Wide value = exponential(key);
        add_compensated(value, sum, correction);
        if constexpr (std::same_as<T, Acc>) {
            output[key] = static_cast<T>(value);
        }
    }
    for (std::size_t key = 0; key < output.size(); ++key) {
        if constexpr (std::same_as<T, Acc>) {
            output[key] = static_cast<T>(output[key] / sum);
        } else {
            // f16 只在最终写回时舍入，不为每个工作线程分配临时行。
            output[key] = static_cast<T>(static_cast<Acc>(exponential(key) / sum));
        }
    }
}

// dX = scale * P * (dP - dot(P, dP))。按写回后的概率和归一化，修正低精度舍入。
template<TrainingValue T, typename Read>
void causal_softmax_gradient(
    const Read& p, const Read& dy, std::size_t query, accumulator_t<T> scale, std::span<T> output
) noexcept {
    using Acc = accumulator_t<T>;
    using Wide = std::common_type_t<double, Acc>;
    Wide mass{}, mass_correction{};
    Acc maximum{};
    Wide peak_low{}, peak_high{}, largest_dy{};
    for (std::size_t key = 0; key < output.size(); ++key) {
        const auto probability = static_cast<Acc>(p(query, key));
        if (probability == 0) {
            continue;
        }
        const Wide upstream = static_cast<Acc>(dy(query, key));
        if constexpr (std::same_as<T, Wide>) {
            add_compensated(probability, mass, mass_correction);
        } else {
            mass += probability;
        }
        if (probability > maximum) {
            maximum = probability;
            peak_low = peak_high = upstream;
        } else if (probability == maximum) {
            peak_low = std::min(peak_low, upstream);
            peak_high = std::max(peak_high, upstream);
        }
        if constexpr (std::same_as<T, Wide>) {
            largest_dy = std::max(largest_dy, std::abs(upstream));
        }
    }
    // 以峰值项的 dP 为基准保留接近饱和的小梯度。并列峰值取区间中点，避免依赖键的顺序。
    const Wide anchor = peak_low == peak_high ? peak_low : 0.5 * peak_low + 0.5 * peak_high;
    // 两次减法需要四倍余量。若 dP 很小，可在乘小概率前先放大差值，避免乘积下溢。
    const Wide factor = largest_dy > std::numeric_limits<Wide>::max() / 4 ? 0.25 : 1.;
    const bool prescale = std::same_as<T, Wide> && scale > 1 && largest_dy <= 0.25;
    const Wide origin = factor * anchor;
    const auto centered = [&](std::size_t key) {
        const Wide delta = factor * static_cast<Acc>(dy(query, key)) - origin;
        return prescale ? delta * scale : delta;
    };
    Wide dot{};
    Wide correction{};
    for (std::size_t key = 0; key < output.size(); ++key) {
        const auto probability = static_cast<Acc>(p(query, key));
        if (probability != 0) {
            add_compensated(probability * centered(key), dot, correction);
        }
    }
    const Wide inverse_mass = mass == 0 ? 0. : 1. / mass;
    const Wide mean = dot * inverse_mass;
    // 放大系数先与概率合并，缩小系数最后应用，避免中间值上溢或下溢。
    const Wide amplify = prescale ? 1. : std::max<Wide>(1., scale);
    const Wide restore = std::min<Wide>(1., scale) / factor;
    for (std::size_t key = 0; key < output.size(); ++key) {
        const auto probability = static_cast<Acc>(p(query, key));
        const Wide value = probability == 0 ? 0. : (probability * amplify * inverse_mass) * (centered(key) - mean) * restore;
        output[key] = static_cast<T>(static_cast<Acc>(value));
    }
}

} // namespace neuralforge::detail
