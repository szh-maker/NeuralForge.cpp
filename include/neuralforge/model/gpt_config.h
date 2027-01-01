#pragma once

#include <cstddef>
#include <expected>
#include <limits>

#include <neuralforge/engine/engine_result.h>

namespace neuralforge {

// 仅描述模型结构。block_size 是学习位置表的行数，也是可接受的最大序列长度。
struct GPTConfig {
    std::size_t vocab_size{};
    std::size_t block_size{};
    std::size_t num_layers{};
    std::size_t num_heads{};
    std::size_t embed_dim{};
    std::size_t hidden_dim{};  // 0 表示 4 * embed_dim
    bool tie_weights{true};
};

namespace detail {

// 输入已展开默认隐藏宽度。按独立可训练标量计数，绑定的词表只计一次。
[[nodiscard]] inline EngineResult<std::size_t> gpt_parameter_count(const GPTConfig& config) noexcept {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    const auto add_product = [](std::size_t& sum, std::size_t rows, std::size_t cols) {
        if (rows != 0 && cols > (limit - sum) / rows) {
            return false;
        }
        sum += rows * cols;
        return true;
    };
    const auto c = config.embed_dim;
    const auto d = config.hidden_dim;
    // 每块有四个注意力投影、两个前馈投影，以及两组 LayerNorm 的缩放和平移。
    std::size_t block = d;
    std::size_t total = 0;
    if (c > limit / 4 || !add_product(block, 4 * c, c) || !add_product(block, 2 * c, d) ||
        !add_product(block, 9, c) || !add_product(total, config.num_layers, block) ||
        !add_product(total, config.vocab_size, c) || !add_product(total, config.block_size, c) ||
        !add_product(total, 2, c) || (!config.tie_weights && !add_product(total, config.vocab_size, c))) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    return total;
}

[[nodiscard]] inline EngineResult<GPTConfig> resolve_gpt_config(GPTConfig config) noexcept {
    if (config.vocab_size == 0 || config.block_size == 0 || config.num_layers == 0 ||
        config.num_heads == 0 || config.embed_dim == 0 || config.embed_dim % config.num_heads != 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (config.hidden_dim == 0) {
        if (config.embed_dim > std::numeric_limits<std::size_t>::max() / 4) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
        config.hidden_dim = 4 * config.embed_dim;
    }
    if (auto count = gpt_parameter_count(config); !count) {
        return std::unexpected(count.error());
    }
    return config;
}

} // namespace detail

} // namespace neuralforge
