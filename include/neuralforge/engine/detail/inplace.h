#pragma once

#include <cmath>
#include <cstddef>
#include <expected>
#include <span>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/detail/integer.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>

namespace neuralforge::detail {

// 引擎保证两个区间等长，且完全重合或互不相交。先验证整批，避免溢出时留下部分写入。
template<typename T>
[[nodiscard]] EngineResult<void> add_to_span(std::span<T> dst, std::span<const T> src) {
    if constexpr (CheckedInteger<T>) {
        for (std::size_t i = 0; i < dst.size(); ++i) {
            if (addition_overflows(dst[i], src[i])) {
                return std::unexpected(EngineError{EngineErrorCode::arithmetic_overflow});
            }
        }
    }
    for (std::size_t i = 0; i < dst.size(); ++i) {
        dst[i] += src[i];
    }
    return {};
}

template<TrainingValue T>
void add_scaled_to_span(std::span<T> dst, std::span<const T> src, accumulator_t<T> alpha) {
    using Acc = accumulator_t<T>;
    for (std::size_t i = 0; i < dst.size(); ++i) {
        dst[i] = static_cast<T>(static_cast<Acc>(dst[i]) + alpha * static_cast<Acc>(src[i]));
    }
}

// 一阶、二阶矩只使用梯度，权重衰减直接作用于更新前的参数。
template<bool Precomputed = false, TrainingValue T>
void adamw_update_span(
    std::span<T> value, std::span<const T> gradient,
    std::span<accumulator_t<T>> first, std::span<accumulator_t<T>> second,
    const AdamWUpdate<accumulator_t<T>>& update
) noexcept {
    using Acc = accumulator_t<T>;
    const auto root = Precomputed ? Acc{1} : std::sqrt(update.correction2);
    for (std::size_t i = 0; i < value.size(); ++i) {
        const Acc g = static_cast<Acc>(gradient[i]);
        const Acc m = update.beta1 * first[i] + (1 - update.beta1) * g;
        const Acc v = update.beta2 * second[i] + ((1 - update.beta2) * g) * g;
        first[i] = m;
        second[i] = v;
        Acc direction;
        if constexpr (Precomputed) {
            // 调用方已将偏差修正并入学习率和 epsilon。
            direction = m / (std::sqrt(v) + update.epsilon);
        } else {
            // 分别开方，避免 v / correction2 的中间结果溢出。
            direction = (m / update.correction1) / (std::sqrt(v) / root + update.epsilon);
        }
        value[i] = static_cast<T>(static_cast<Acc>(value[i]) * update.decay_factor - update.learning_rate * direction);
    }
}

} // namespace neuralforge::detail
