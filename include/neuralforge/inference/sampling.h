#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <new>
#include <random>
#include <ranges>
#include <span>
#include <type_traits>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>

namespace neuralforge {

struct SamplingConfig {
    double temperature = 1.0;  // 0 表示贪心，其余取正有限值。
    std::size_t top_k = 0;     // 0 保留整个词表，1 表示贪心。
};

[[nodiscard]] inline bool valid_sampling_config(SamplingConfig config, std::size_t vocab_size) noexcept {
    return vocab_size != 0 && config.top_k <= vocab_size && config.temperature >= 0 && std::isfinite(config.temperature);
}

namespace detail {

// 生成循环可在多步之间复用 Top-K 的下标缓冲区。全词表和贪心采样无需分配。
template<TrainingValue T>
[[nodiscard]] EngineResult<std::size_t> sample_token(std::span<const T> logits, std::mt19937_64& rng, SamplingConfig config, std::vector<std::size_t>& candidates) {
    if (!valid_sampling_config(config, logits.size())) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    using Wide = std::common_type_t<accumulator_t<T>, double>;
    const auto score = [logits](std::size_t id) -> Wide { return static_cast<accumulator_t<T>>(logits[id]); };
    Wide maximum = -std::numeric_limits<Wide>::infinity();
    std::size_t best = 0;
    for (std::size_t id = 0; id < logits.size(); ++id) {
        const auto value = score(id);
        if (std::isnan(value) || value == std::numeric_limits<Wide>::infinity()) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        if (value > maximum) {
            maximum = value;
            best = id;
        }
    }
    if (!std::isfinite(maximum)) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (config.temperature == 0 || config.top_k == 1 || logits.size() == 1) {
        return best;
    }

    const bool limited = config.top_k != 0 && config.top_k < logits.size();
    if (limited) {
        if (config.top_k > candidates.max_size()) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
        try {
            candidates.resize(config.top_k);
        } catch (const std::bad_alloc&) {
            return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
        }
        const auto ids = std::views::iota(std::size_t{0}, logits.size());
        std::partial_sort_copy(ids.begin(), ids.end(), candidates.begin(), candidates.end(), [&](std::size_t a, std::size_t b) {
            return score(a) == score(b) ? a < b : score(a) > score(b);
        });
    }
    const auto count = limited ? candidates.size() : logits.size();
    const auto id_at = [&](std::size_t i) { return limited ? candidates[i] : i; };
    const auto weight = [&](std::size_t id) {
        const auto value = score(id);
        // 异号时先缩放，避免差值溢出。同号时先求差，保留接近最大值的分数差异。
        if (maximum > 0 && value < 0) {
            return std::exp(value / config.temperature - maximum / config.temperature);
        }
        return std::exp((value - maximum) / config.temperature);
    };
    Wide total = 0;
    for (std::size_t i = 0; i < count; ++i) {
        total += weight(id_at(i));
    }
    // 取随机数的高 53 位构造 [0,1)，固定每次抽样只推进一次随机流。
    const auto threshold = static_cast<double>(rng() >> 11) * 0x1p-53 * total;
    Wide cumulative = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto id = id_at(i);
        cumulative += weight(id);
        if (threshold < cumulative) {
            return id;
        }
    }
    return best;
}

} // namespace detail

// 从一行未归一化得分采样。并列时较小 ID 优先入选，负无穷的权重为零。
// 空词表、无有限候选、NaN、正无穷或无效配置返回 invalid_argument。失败和贪心都不推进随机流。
template<TrainingValue T>
[[nodiscard]] EngineResult<std::size_t> sample_token(std::span<const T> logits, std::mt19937_64& rng, SamplingConfig config = {}) {
    std::vector<std::size_t> candidates;
    return detail::sample_token(logits, rng, config, candidates);
}

} // namespace neuralforge
