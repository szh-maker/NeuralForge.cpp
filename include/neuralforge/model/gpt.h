#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <new>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/model/gpt_config.h>
#include <neuralforge/model/transformer_block.h>
#include <neuralforge/nn/detail/sequence.h>
#include <neuralforge/nn/embedding.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/layer_norm.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/lm_head.h>
#include <neuralforge/nn/parameter.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept CreatesGPT = CreatesTransformer<E, T> && EmbeddingForward<E, T> && LMHeadProjection<E, T> && ChecksMatrix<E, T>;

template<typename E, typename T>
concept GPTForward = EmbeddingTrain<E, T> && ChecksMatrix<E, std::size_t> && GeneratesTensor<E, std::size_t> &&
    TransformerForward<E, T> && LMHeadProjection<E, T>;

template<typename E, typename T>
concept GPTLastForward = GPTForward<E, T> && requires(const E& engine, const Tensor<T>& hidden) {
    { engine.slice_view(hidden, 1, 0, 1) } -> std::same_as<EngineResult<Tensor<T>>>;
    { engine.clone(hidden) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept GPTBackward = LMHeadProjection<E, T> && TransformerBackward<E, T> && EmbeddingBackward<E, T>;

} // namespace detail

// 因果解码器。输入为连续的词 ID [B,T]，输出为未经归一化的 [B,T,V]。
// B 可为零，1 <= T <= block_size。每行的位置从 0 开始，标签移位由调用方处理。
template<TrainingValue T>
class GPT {
    using Table = Embedding<T>;
    using Block = TransformerBlock<T>;
    using Norm = LayerNorm<T>;
    using Head = LMHead<T>;
    using Ids = std::pair<EmbeddingIds, EmbeddingIds>;
    using BlockPasses = std::vector<typename Block::TrainingPass>;

public:
    using value_type = T;
    using Parameters = std::vector<Parameter<T>>;
    using Gradients = std::vector<Tensor<T>>;

    GPT(const GPT&) = default;
    GPT(GPT&&) noexcept = default;
    GPT& operator=(GPT other) noexcept;

    class TrainingPass {
    public:
        TrainingPass(TrainingPass&&) noexcept = default;
        TrainingPass& operator=(TrainingPass&&) noexcept = default;

        Tensor<T> output;

    private:
        friend class GPT;
        TrainingPass(
            typename Table::TrainingPass tokens, typename Table::TrainingPass positions, BlockPasses blocks,
            typename Norm::TrainingPass norm, typename Head::TrainingPass head) noexcept;

        typename Table::TrainingPass tokens_;
        typename Table::TrainingPass positions_;
        BlockPasses blocks_;
        typename Norm::TrainingPass norm_;
        typename Head::TrainingPass head_;
    };

    // 各块独立初始化。复制模型共享参数，重新 create 获得独立模型。
    template<detail::CreatesGPT<T> Engine>
    [[nodiscard]] static EngineResult<GPT> create(const Engine& engine, GPTConfig config, std::mt19937_64& rng = default_initializer_rng());

    [[nodiscard]] const GPTConfig& config() const & noexcept;
    const GPTConfig& config() const && = delete;
    [[nodiscard]] std::size_t parameter_count() const noexcept;

    // 顺序为词表、位置表、各块、最终归一化、可选的独立投影。每次绑定新的零梯度。
    template<detail::BindsParameters<T> Engine>
    [[nodiscard]] EngineResult<Parameters> make_parameters(const Engine& engine) const;

    // 按相同顺序返回共享存储的参数值，保留原布局，不分配梯度。绑定词表只返回一次。
    template<detail::ChecksMatrix<T> Engine>
    [[nodiscard]] EngineResult<std::vector<Tensor<T>>> parameter_values(const Engine& engine) const;

    template<detail::GPTForward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<std::size_t>& ids) const;

    // 输入约束和 forward 相同。只归一化并投影每行的最后一个位置，返回 [B,1,V]。
    template<detail::GPTLastForward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward_last(const Engine& engine, const Tensor<std::size_t>& ids) const;

    // 记录保留独立 ID 快照。可以复用 ids 或移走 output，反向完成前须保持参数不变。
    template<detail::GPTForward<T> Engine>
    requires detail::LayerNormTrain<Engine, T>
    [[nodiscard]] EngineResult<TrainingPass> forward_train(const Engine& engine, const Tensor<std::size_t>& ids) const;

    // dy 与输出同形。离散 ID 无梯度，返回值与 make_parameters 一一对应。
    template<detail::GPTBackward<T> Engine>
    [[nodiscard]] EngineResult<Gradients> backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const;

    // 供 CrossEntropyLoss 使用的 [V,B*T] 共享视图，以及对应的列布局反向入口。
    template<detail::LMHeadProjection<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> logits_view(const Engine& engine, const Tensor<T>& output) const;

    template<detail::GPTBackward<T> Engine>
    [[nodiscard]] EngineResult<Gradients> backward_columns(const Engine& engine, const TrainingPass& pass, const Tensor<T>& gradient) const;

private:
    GPT(GPTConfig config, Table tokens, Table positions, std::vector<Block> blocks, Norm norm, Head head) noexcept;

    [[nodiscard]] static std::size_t parameter_groups(const GPTConfig& config) noexcept;

    template<typename U, typename Collect>
    [[nodiscard]] EngineResult<std::vector<U>> collect_parameters(Collect&& collect) const;

    template<typename Engine>
    [[nodiscard]] EngineResult<Ids> prepare_ids(const Engine& engine, const Tensor<std::size_t>& ids) const;

    template<bool LastOnly, typename Engine>
    [[nodiscard]] EngineResult<Tensor<T>> run_forward(const Engine& engine, const Tensor<std::size_t>& ids) const;

    template<typename Engine>
    [[nodiscard]] EngineResult<Gradients> propagate(const Engine& engine, const TrainingPass& pass, EngineResult<typename Head::Gradients> head) const;

    GPTConfig config_;
    Table token_embedding_;
    Table position_embedding_;
    std::vector<Block> blocks_;
    Norm final_norm_;
    Head lm_head_;
};

template<TrainingValue T>
GPT<T>::TrainingPass::TrainingPass(
    typename Table::TrainingPass tokens, typename Table::TrainingPass positions, BlockPasses blocks,
    typename Norm::TrainingPass norm, typename Head::TrainingPass head
) noexcept : output(std::move(head.output)), tokens_(std::move(tokens)), positions_(std::move(positions)),
             blocks_(std::move(blocks)), norm_(std::move(norm)), head_(std::move(head)) {}

template<TrainingValue T>
GPT<T>::GPT(GPTConfig config, Table tokens, Table positions, std::vector<Block> blocks, Norm norm, Head head) noexcept
    : config_(config), token_embedding_(std::move(tokens)), position_embedding_(std::move(positions)),
      blocks_(std::move(blocks)), final_norm_(std::move(norm)), lm_head_(std::move(head)) {}

template<TrainingValue T>
GPT<T>& GPT<T>::operator=(GPT other) noexcept {
    // 先完成整组块的复制，分配失败时仍保留原模型的词表绑定和层数。
    config_ = other.config_;
    token_embedding_ = std::move(other.token_embedding_);
    position_embedding_ = std::move(other.position_embedding_);
    blocks_ = std::move(other.blocks_);
    final_norm_ = std::move(other.final_norm_);
    lm_head_ = std::move(other.lm_head_);
    return *this;
}

template<TrainingValue T>
std::size_t GPT<T>::parameter_groups(const GPTConfig& config) noexcept {
    return config.num_layers * std::tuple_size_v<typename Block::Parameters> + (config.tie_weights ? 4u : 5u);
}

template<TrainingValue T>
template<detail::CreatesGPT<T> Engine>
auto GPT<T>::create(const Engine& engine, GPTConfig config, std::mt19937_64& rng) -> EngineResult<GPT> {
    auto resolved = detail::resolve_gpt_config(config);
    if (!resolved) {
        return std::unexpected(resolved.error());
    }
    config = *resolved;
    // 在消耗随机数前检查参数字节数及训练所需的各个容器上限。
    const auto count = detail::gpt_parameter_count(config);
    std::vector<Block> blocks;
    if (!count || *count > std::numeric_limits<std::size_t>::max() / sizeof(T) ||
        config.num_layers > blocks.max_size() || config.num_layers > BlockPasses{}.max_size() ||
        parameter_groups(config) > Parameters{}.max_size() || parameter_groups(config) > Gradients{}.max_size()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    try {
        blocks.reserve(config.num_layers);
        auto tokens = Table::create(engine, config.vocab_size, config.embed_dim, rng);
        if (!tokens) {
            return std::unexpected(tokens.error());
        }
        auto positions = Table::create(engine, config.block_size, config.embed_dim, rng);
        if (!positions) {
            return std::unexpected(positions.error());
        }
        for (std::size_t i = 0; i < config.num_layers; ++i) {
            auto block = Block::create(engine, config.embed_dim, config.num_heads, config.hidden_dim, rng);
            if (!block) {
                return std::unexpected(block.error());
            }
            blocks.push_back(std::move(*block));
        }
        auto norm = Norm::create(engine, config.embed_dim);
        if (!norm) {
            return std::unexpected(norm.error());
        }
        auto head = config.tie_weights ? Head::tie(engine, *tokens)
                                       : Head::create(engine, config.vocab_size, config.embed_dim, rng);
        if (!head) {
            return std::unexpected(head.error());
        }
        return GPT(config, std::move(*tokens), std::move(*positions), std::move(blocks), std::move(*norm), std::move(*head));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
const GPTConfig& GPT<T>::config() const & noexcept {
    return config_;
}

template<TrainingValue T>
std::size_t GPT<T>::parameter_count() const noexcept {
    return token_embedding_.num_embeddings() == 0 ? 0 : *detail::gpt_parameter_count(config_);
}

template<TrainingValue T>
template<detail::BindsParameters<T> Engine>
auto GPT<T>::make_parameters(const Engine& engine) const -> EngineResult<Parameters> {
    return collect_parameters<Parameter<T>>([&](const auto& layer) { return layer.make_parameters(engine); });
}

template<TrainingValue T>
template<detail::ChecksMatrix<T> Engine>
EngineResult<std::vector<Tensor<T>>> GPT<T>::parameter_values(const Engine& engine) const {
    return collect_parameters<Tensor<T>>([&]<typename Layer>(const Layer& layer) {
        if constexpr (std::same_as<Layer, Block>) {
            return layer.parameter_values(engine);
        } else if constexpr (std::same_as<Layer, Norm>) {
            return detail::parameter_values(engine, layer.gamma(), layer.beta());
        } else {
            return detail::parameter_values(engine, layer.weight());
        }
    });
}

template<TrainingValue T>
template<typename U, typename Collect>
EngineResult<std::vector<U>> GPT<T>::collect_parameters(Collect&& collect) const {
    if (token_embedding_.num_embeddings() == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    try {
        std::vector<U> params;
        params.reserve(parameter_groups(config_));
        const auto append = [&](const auto& layer) -> EngineResult<void> {
            auto values = collect(layer);
            if (!values) {
                return std::unexpected(values.error());
            }
            for (auto& value : *values) {
                params.push_back(std::move(value));
            }
            return {};
        };
        if (auto status = append(token_embedding_); !status) {
            return std::unexpected(status.error());
        }
        if (auto status = append(position_embedding_); !status) {
            return std::unexpected(status.error());
        }
        for (const auto& block : blocks_) {
            if (auto status = append(block); !status) {
                return std::unexpected(status.error());
            }
        }
        if (auto status = append(final_norm_); !status) {
            return std::unexpected(status.error());
        }
        if (!config_.tie_weights) {
            if (auto status = append(lm_head_); !status) {
                return std::unexpected(status.error());
            }
        }
        return params;
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<typename Engine>
auto GPT<T>::prepare_ids(const Engine& engine, const Tensor<std::size_t>& ids) const -> EngineResult<Ids> {
    if (token_embedding_.num_embeddings() == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (auto status = engine.check_matrix(ids); !status) {
        return std::unexpected(status.error());
    }
    const auto& shape = ids.layout().shape();
    const auto length = shape.dimensions()[1];
    if (length == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    if (length > config_.block_size) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    // 先完成两组 ID 的宿主校验，再发出查表操作，避免两次查表之间发生设备同步。
    auto words = engine.prepare_embedding_ids(token_embedding_.weight(), ids);
    if (!words) {
        return std::unexpected(words.error());
    }
    auto offsets = engine.template generate<std::size_t>(shape, [length, i = std::size_t{}]() mutable {
        return i++ % length;
    });
    if (!offsets) {
        return std::unexpected(offsets.error());
    }
    auto indices = engine.prepare_embedding_ids(position_embedding_.weight(), *offsets);
    if (!indices) {
        return std::unexpected(indices.error());
    }
    return Ids(std::move(*words), std::move(*indices));
}

template<TrainingValue T>
template<detail::GPTForward<T> Engine>
EngineResult<Tensor<T>> GPT<T>::forward(const Engine& engine, const Tensor<std::size_t>& ids) const {
    return run_forward<false>(engine, ids);
}

template<TrainingValue T>
template<detail::GPTLastForward<T> Engine>
EngineResult<Tensor<T>> GPT<T>::forward_last(const Engine& engine, const Tensor<std::size_t>& ids) const {
    return run_forward<true>(engine, ids);
}

template<TrainingValue T>
template<bool LastOnly, typename Engine>
EngineResult<Tensor<T>> GPT<T>::run_forward(const Engine& engine, const Tensor<std::size_t>& ids) const {
    const auto inputs = prepare_ids(engine, ids);
    if (!inputs) {
        return std::unexpected(inputs.error());
    }
    auto hidden = token_embedding_.forward(engine, inputs->first);
    if (!hidden) {
        return hidden;
    }
    {
        auto positions = position_embedding_.forward(engine, inputs->second);
        if (!positions) {
            return positions;
        }
        if (auto status = engine.add_inplace(*hidden, *positions); !status) {
            return std::unexpected(status.error());
        }
    }
    for (const auto& block : blocks_) {
        hidden = block.forward(engine, *hidden);
        if (!hidden) {
            return hidden;
        }
    }
    if constexpr (LastOnly) {
        const auto length = ids.layout().shape().dimensions()[1];
        auto last = engine.slice_view(*hidden, 1, length - 1, 1);
        if (!last) {
            return last;
        }
        // 单序列直接借用末行。多序列的末行之间可能有间隔，归一化前再整理为连续存储。
        hidden = last->layout().is_contiguous() ? std::move(last) : engine.clone(*last);
        if (!hidden) {
            return hidden;
        }
    }
    auto normalized = final_norm_.forward(engine, *hidden);
    if (!normalized) {
        return normalized;
    }
    return lm_head_.forward(engine, *normalized);
}

template<TrainingValue T>
template<detail::GPTForward<T> Engine>
requires detail::LayerNormTrain<Engine, T>
auto GPT<T>::forward_train(const Engine& engine, const Tensor<std::size_t>& ids) const -> EngineResult<TrainingPass> {
    const auto inputs = prepare_ids(engine, ids);
    if (!inputs) {
        return std::unexpected(inputs.error());
    }
    auto tokens = token_embedding_.forward_train(engine, inputs->first);
    if (!tokens) {
        return std::unexpected(tokens.error());
    }
    auto positions = position_embedding_.forward_train(engine, inputs->second);
    if (!positions) {
        return std::unexpected(positions.error());
    }
    auto hidden = std::move(tokens->output);
    {
        // 查表反向只依赖 ID，位置向量相加后即可释放。
        auto vectors = std::move(positions->output);
        if (auto status = engine.add_inplace(hidden, vectors); !status) {
            return std::unexpected(status.error());
        }
    }
    try {
        BlockPasses passes;
        passes.reserve(blocks_.size());
        for (const auto& block : blocks_) {
            auto next = block.forward_train(engine, hidden);
            if (!next) {
                return std::unexpected(next.error());
            }
            hidden = std::move(next->output);
            passes.push_back(std::move(*next));
        }
        auto norm = final_norm_.forward_train(engine, hidden);
        if (!norm) {
            return std::unexpected(norm.error());
        }
        auto head = lm_head_.forward_train(engine, norm->output);
        if (!head) {
            return std::unexpected(head.error());
        }
        return TrainingPass(std::move(*tokens), std::move(*positions), std::move(passes), std::move(*norm), std::move(*head));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<detail::LMHeadProjection<T> Engine>
EngineResult<Tensor<T>> GPT<T>::logits_view(const Engine& engine, const Tensor<T>& output) const {
    return lm_head_.logits_view(engine, output);
}

template<TrainingValue T>
template<detail::GPTBackward<T> Engine>
auto GPT<T>::backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const -> EngineResult<Gradients> {
    return propagate(engine, pass, lm_head_.backward(engine, pass.head_, dy));
}

template<TrainingValue T>
template<detail::GPTBackward<T> Engine>
auto GPT<T>::backward_columns(const Engine& engine, const TrainingPass& pass, const Tensor<T>& gradient) const -> EngineResult<Gradients> {
    return propagate(engine, pass, lm_head_.backward_columns(engine, pass.head_, gradient));
}

template<TrainingValue T>
template<typename Engine>
auto GPT<T>::propagate(const Engine& engine, const TrainingPass& pass, EngineResult<typename Head::Gradients> head) const -> EngineResult<Gradients> {
    if (!head) {
        return std::unexpected(head.error());
    }
    if (pass.blocks_.size() != blocks_.size()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    try {
        Gradients gradients;
        gradients.reserve(parameter_groups(config_));
        // 反向遍历时组内也倒序收集，最后统一翻转到 make_parameters 的顺序。
        const auto append_reverse = [&](auto& group) {
            for (auto it = group.rbegin(); it != group.rend(); ++it) {
                gradients.push_back(std::move(*it));
            }
        };
        if (!config_.tie_weights) {
            gradients.push_back(std::move(head->dw));
        }
        auto dx = std::move(head->dx);
        auto norm = final_norm_.backward(engine, pass.norm_, dx);
        if (!norm) {
            return std::unexpected(norm.error());
        }
        append_reverse(norm->dparams);
        dx = std::move(norm->dx);
        for (std::size_t i = blocks_.size(); i > 0; --i) {
            auto block = blocks_[i - 1].backward(engine, pass.blocks_[i - 1], dx);
            if (!block) {
                return std::unexpected(block.error());
            }
            append_reverse(block->dparams);
            dx = std::move(block->dx);
        }
        auto positions = position_embedding_.backward(engine, pass.positions_, dx);
        if (!positions) {
            return std::unexpected(positions.error());
        }
        gradients.push_back(std::move(*positions));
        auto tokens = token_embedding_.backward(engine, pass.tokens_, dx);
        if (!tokens) {
            return std::unexpected(tokens.error());
        }
        if (config_.tie_weights) {
            if (auto status = engine.add_inplace(*tokens, head->dw); !status) {
                return std::unexpected(status.error());
            }
        }
        gradients.push_back(std::move(*tokens));
        std::reverse(gradients.begin(), gradients.end());
        return gradients;
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

} // namespace neuralforge
