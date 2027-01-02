#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <expected>
#include <new>
#include <random>
#include <span>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/inference/sampling.h>
#include <neuralforge/model/gpt.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept GenerationEngine = GPTLastForward<E, T> && requires(
    const E& engine, const Shape& shape, std::span<const std::size_t> ids,
    const Tensor<T>& output, std::span<T> destination
) {
    { engine.valid() } -> std::same_as<bool>;
    { engine.template from_host<std::size_t>(shape, ids) } -> std::same_as<EngineResult<Tensor<std::size_t>>>;
    { engine.read(output, destination) } -> std::same_as<EngineResult<void>>;
};

} // namespace detail

// 单序列自回归生成。返回完整非空提示和 max_new_tokens 个新 ID，零步只复制提示。
// 每步用最后 block_size 个 ID 重新计算上下文，位置从零开始。失败时保留调用者的随机流。
// 所有提示 ID 都须在词表范围内。Metal 生成新 ID 时自行开启命令批次，嵌套调用返回 invalid_argument。
template<TrainingValue T, detail::GenerationEngine<T> Engine>
[[nodiscard]] EngineResult<std::vector<std::size_t>> generate(
    const Engine& engine, const GPT<T>& model, std::span<const std::size_t> prompt,
    std::size_t max_new_tokens, std::mt19937_64& rng, SamplingConfig config = {}
) {
    if (!engine.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    const auto& spec = model.config();
    if (model.parameter_count() == 0 || prompt.empty() || !valid_sampling_config(config, spec.vocab_size) ||
        std::ranges::any_of(prompt, [&](std::size_t id) { return id >= spec.vocab_size; })) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }

    std::vector<std::size_t> tokens, candidates;
    std::vector<T> logits;
    if (prompt.size() > tokens.max_size() || max_new_tokens > tokens.max_size() - prompt.size() ||
        spec.vocab_size > logits.max_size()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    try {
        tokens.reserve(prompt.size() + max_new_tokens);
        tokens.insert(tokens.end(), prompt.begin(), prompt.end());
        if (max_new_tokens == 0) {
            return tokens;
        }
        logits.resize(spec.vocab_size);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }

    auto next_rng = rng;
    const auto decode = [&]() -> EngineResult<void> {
        for (std::size_t step = 0; step < max_new_tokens; ++step) {
            const auto length = std::min(tokens.size(), spec.block_size);
            const auto shape = Shape::create({1, length});
            if (!shape) {
                return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
            }
            const auto context = std::span<const std::size_t>{tokens}.last(length);
            const auto ids = engine.template from_host<std::size_t>(*shape, context);
            if (!ids) {
                return std::unexpected(ids.error());
            }
            const auto scores = model.forward_last(engine, *ids);
            if (!scores) {
                return std::unexpected(scores.error());
            }
            // 只读回一个词表。下一次前向依赖本次采出的 ID。
            if (auto result = engine.read(*scores, std::span<T>{logits}); !result) {
                return result;
            }
            const auto token = detail::sample_token(std::span<const T>{logits}, next_rng, config, candidates);
            if (!token) {
                return std::unexpected(token.error());
            }
            tokens.push_back(*token);
        }
        return {};
    };
    EngineResult<void> status;
    if constexpr (requires { { engine.with_command_batch(decode) } -> std::same_as<EngineResult<void>>; }) {
        status = engine.with_command_batch(decode);
    } else {
        status = decode();
    }
    if (!status) {
        return std::unexpected(status.error());
    }
    rng = next_rng;
    return tokens;
}

} // namespace neuralforge
