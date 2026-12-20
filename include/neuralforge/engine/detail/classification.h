#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <span>
#include <type_traits>

#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/engine/detail/normalized_exp.h>
#include <neuralforge/engine/engine_result.h>

namespace neuralforge::detail {

// dims 是得分形状，整数标签只读取第 0 行。
template<typename TargetReader>
[[nodiscard]] EngineResult<void> check_target_values(const TargetReader& y_at, std::span<const std::size_t> dims) {
    using Target = std::remove_cvref_t<decltype(y_at(0, 0))>;
    for (std::size_t col = 0; col < dims[1]; ++col) {
        if constexpr (std::integral<Target>) {
            const Target label = y_at(0, col);
            if (label < 0 || static_cast<std::make_unsigned_t<Target>>(label) >= dims[0]) {
                return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
            }
        } else {
            using Acc = accumulator_t<Target>;
            using Wide = std::common_type_t<double, Acc>;
            // 接受标签存储类型的舍入误差，保留原始权重参与损失和梯度计算。
            constexpr Wide tolerance = std::same_as<Target, f16> ? 1. / 1024 : std::same_as<Target, float> ? 1e-6 : 1e-12;
            Wide sum{};
            Wide correction{};
            for (std::size_t row = 0; row < dims[0]; ++row) {
                const Wide weight = static_cast<Acc>(y_at(row, col));
                if (!(weight >= 0 && weight <= 1)) {
                    return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
                }
                add_compensated(weight, sum, correction);
            }
            if (std::abs(sum - 1) > tolerance) {
                return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
            }
        }
    }
    return {};
}

// 调用方已验证至少有一行。读取逻辑行号，负步长和广播视图使用相同的并列规则。
template<typename Reader>
[[nodiscard]] EngineResult<std::size_t> column_argmax(const Reader& at, std::size_t rows, std::size_t col) {
    using Acc = accumulator_t<decltype(at(0, col))>;
    std::size_t best = 0;
    Acc maximum = static_cast<Acc>(at(0, col));
    for (std::size_t row = 1; row < rows; ++row) {
        const Acc value = static_cast<Acc>(at(row, col));
        if (std::isnan(value)) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        if (value > maximum) {
            maximum = value;
            best = row;
        }
    }
    if (!std::isfinite(maximum)) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return best;
}

// 形状与标签值已经校验。逐列处理类别对，无需构造完整的预测或独热张量。
template<typename ScoreReader, typename TargetReader, typename Visit>
[[nodiscard]] EngineResult<void> visit_class_pairs(const ScoreReader& score_at, const TargetReader& target_at, std::span<const std::size_t> dims, Visit visit) {
    using Target = std::remove_cvref_t<decltype(target_at(0, 0))>;
    for (std::size_t col = 0; col < dims[1]; ++col) {
        const auto prediction = column_argmax(score_at, dims[0], col);
        if (!prediction) {
            return std::unexpected(prediction.error());
        }
        if constexpr (std::integral<Target>) {
            visit(static_cast<std::size_t>(target_at(0, col)), *prediction);
        } else {
            const auto truth = column_argmax(target_at, dims[0], col);
            if (!truth) {
                return std::unexpected(truth.error());
            }
            visit(*truth, *prediction);
        }
    }
    return {};
}

} // namespace neuralforge::detail
