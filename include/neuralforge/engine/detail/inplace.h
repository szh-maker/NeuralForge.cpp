#pragma once

#include <cstddef>
#include <expected>
#include <span>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/detail/integer.h>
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

} // namespace neuralforge::detail
