#pragma once

#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>

#include <neuralforge/engine/engine_result.h>

namespace neuralforge::detail {

template<typename T>
concept CheckedInteger = std::integral<T> && !std::same_as<T, bool>;

template<CheckedInteger T>
[[nodiscard]] constexpr bool addition_overflows(T a, T b) noexcept {
    if constexpr (std::signed_integral<T>) {
        if (b < 0) {
            return a < std::numeric_limits<T>::min() - b;
        }
    }
    return a > std::numeric_limits<T>::max() - b;
}

template<CheckedInteger T>
[[nodiscard]] constexpr bool multiplication_overflows(T a, T b) noexcept {
    if (a == 0 || b == 0) {
        return false;
    }
    constexpr T max = std::numeric_limits<T>::max();
    if constexpr (std::signed_integral<T>) {
        // 两个负数相乘时只用 max 作被除数，避免 min / -1 本身溢出。
        constexpr T min = std::numeric_limits<T>::min();
        if (a < 0) {
            return b < 0 ? a < max / b : a < min / b;
        }
        if (b < 0) {
            return b < min / a;
        }
    }
    return a > max / b;
}

// 输入按布局读取，输出为引擎新分配的连续矩阵。每个乘积和中间和都必须能用 T 表示。
template<CheckedInteger T, typename Read>
[[nodiscard]] EngineResult<void> checked_matmul(
    const Read& left, const Read& right, std::span<T> output,
    std::size_t rows, std::size_t inner, std::size_t cols) {
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            T sum{};
            for (std::size_t k = 0; k < inner; ++k) {
                const T a = left(row, k);
                const T b = right(k, col);
                if (multiplication_overflows(a, b)) {
                    return std::unexpected(EngineError{EngineErrorCode::arithmetic_overflow});
                }
                const T product = static_cast<T>(a * b);
                if (addition_overflows(sum, product)) {
                    return std::unexpected(EngineError{EngineErrorCode::arithmetic_overflow});
                }
                sum += product;
            }
            output[row * cols + col] = sum;
        }
    }
    return {};
}

} // namespace neuralforge::detail
