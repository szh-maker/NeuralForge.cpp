#pragma once

#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>

namespace neuralforge::detail {

template<std::integral T>
[[nodiscard]] constexpr bool addition_overflows(T a, T b) noexcept {
    if constexpr (std::signed_integral<T>) {
        if (b < 0) {
            return a < std::numeric_limits<T>::min() - b;
        }
    }
    return a > std::numeric_limits<T>::max() - b;
}

// 引擎保证两个区间等长，且完全重合或互不相交。先验证整批，避免溢出时留下部分写入。
template<typename T>
[[nodiscard]] EngineResult<void> add_to_span(std::span<T> dst, std::span<const T> src) {
    if constexpr (std::integral<T> && !std::same_as<T, bool>) {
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

} // namespace neuralforge::detail
