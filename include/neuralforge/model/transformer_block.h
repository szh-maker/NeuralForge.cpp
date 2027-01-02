#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <random>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/detail/sequence.h>
#include <neuralforge/nn/feed_forward.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/layer_norm.h>
#include <neuralforge/nn/multi_head_attention.h>
#include <neuralforge/nn/parameter.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept TransformerForward = LayerNormForward<E, T> && MultiHeadForward<E, T> && FeedForwardInference<E, T>;

template<typename E, typename T>
concept TransformerBackward = LayerNormBackward<E, T> && MultiHeadBackward<E, T> && FeedForwardBackward<E, T> &&
    AccumulatesGradient<E, T>;

template<typename E, typename T>
concept CreatesTransformer = TransformerForward<E, T> && LayerNormParameters<E, T> && GeneratesTensor<E, T> && CreatesZeros<E, T>;

// 参数值和梯度按同一顺序收集，反向执行的先后次序不改变参数索引。
template<typename Value>
[[nodiscard]] std::array<Value, 12> block_parameters(std::array<Value, 2>& first, std::array<Value, 4>& attention, std::array<Value, 2>& second, std::array<Value, 4>& ffn) {
    return {std::move(first[0]), std::move(first[1]),
            std::move(attention[0]), std::move(attention[1]), std::move(attention[2]), std::move(attention[3]),
            std::move(second[0]), std::move(second[1]),
            std::move(ffn[0]), std::move(ffn[1]), std::move(ffn[2]), std::move(ffn[3])};
}

} // namespace detail

// Pre-LN 因果 Transformer 块。输入、输出和上游梯度均为连续的 [B,T,C]。
// B 可为零，T 必须为正。两条残差只更新分支的新输出，不修改输入和上游梯度。
template<TrainingValue T>
class TransformerBlock {
    using Norm = LayerNorm<T>;
    using Attention = MultiHeadAttention<T>;
    using FFN = FeedForward<T>;

public:
    using value_type = T;
    using Parameters = std::array<Parameter<T>, 12>;

    struct Gradients {
        Tensor<T> dx;
        std::array<Tensor<T>, 12> dparams;
    };

    class TrainingPass {
    public:
        TrainingPass(TrainingPass&&) noexcept = default;
        TrainingPass& operator=(TrainingPass&&) noexcept = default;

        Tensor<T> output;

    private:
        friend class TransformerBlock;
        TrainingPass(typename Norm::TrainingPass first, typename Attention::TrainingPass attention, typename Norm::TrainingPass second, typename FFN::TrainingPass ffn) noexcept;

        typename Norm::TrainingPass first_;
        typename Attention::TrainingPass attention_;
        typename Norm::TrainingPass second_;
        typename FFN::TrainingPass ffn_;
    };

    // C 必须能被正整数 heads 整除。默认前馈隐藏宽度为 4C，两次归一化各自持有独立参数。
    template<detail::CreatesTransformer<T> Engine>
    [[nodiscard]] static EngineResult<TransformerBlock> create(const Engine& engine, std::size_t embed_dim, std::size_t heads, std::mt19937_64& rng = default_initializer_rng());

    template<detail::CreatesTransformer<T> Engine>
    [[nodiscard]] static EngineResult<TransformerBlock> create(
        const Engine& engine, std::size_t embed_dim, std::size_t heads, std::size_t hidden_dim,
        std::mt19937_64& rng = default_initializer_rng());

    [[nodiscard]] std::size_t embed_dim() const noexcept;
    [[nodiscard]] std::size_t num_heads() const noexcept;
    [[nodiscard]] std::size_t hidden_dim() const noexcept;

    // 顺序为 LN1 两项、注意力四项、LN2 两项、前馈四项。各参数共享值并绑定独立零梯度。
    template<detail::BindsParameters<T> Engine>
    [[nodiscard]] EngineResult<Parameters> make_parameters(const Engine& engine) const;

    // 与 make_parameters 顺序一致的共享值张量，不分配梯度。
    template<detail::ChecksMatrix<T> Engine>
    [[nodiscard]] EngineResult<std::array<Tensor<T>, 12>> parameter_values(const Engine& engine) const;

    template<detail::TransformerForward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<T>& input) const;

    // 每次调用返回独立记录。可移出 output，所有反向结束前保持参数不变。
    template<detail::TransformerForward<T> Engine>
    requires detail::LayerNormTrain<Engine, T>
    [[nodiscard]] EngineResult<TrainingPass> forward_train(const Engine& engine, const Tensor<T>& input) const;

    // 仅接受本块或共享副本的记录。dparams 与 make_parameters 一一对应。
    template<detail::TransformerBackward<T> Engine>
    [[nodiscard]] EngineResult<Gradients> backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const;

private:
    TransformerBlock(Norm first, Attention attention, Norm second, FFN ffn) noexcept;

    template<typename U, typename Collect>
    [[nodiscard]] EngineResult<std::array<U, 12>> collect_parameters(Collect&& collect) const;

    Norm first_;
    Attention attention_;
    Norm second_;
    FFN ffn_;
};

template<TrainingValue T>
TransformerBlock<T>::TrainingPass::TrainingPass(typename Norm::TrainingPass first, typename Attention::TrainingPass attention, typename Norm::TrainingPass second, typename FFN::TrainingPass ffn) noexcept
    : output(std::move(ffn.output)), first_(std::move(first)), attention_(std::move(attention)),
      second_(std::move(second)), ffn_(std::move(ffn)) {}

template<TrainingValue T>
TransformerBlock<T>::TransformerBlock(Norm first, Attention attention, Norm second, FFN ffn) noexcept
    : first_(std::move(first)), attention_(std::move(attention)), second_(std::move(second)), ffn_(std::move(ffn)) {}

template<TrainingValue T>
template<detail::CreatesTransformer<T> Engine>
auto TransformerBlock<T>::create(const Engine& engine, std::size_t embed_dim, std::size_t heads, std::mt19937_64& rng) -> EngineResult<TransformerBlock> {
    if (embed_dim > std::numeric_limits<std::size_t>::max() / 4) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    return create(engine, embed_dim, heads, 4 * embed_dim, rng);
}

template<TrainingValue T>
template<detail::CreatesTransformer<T> Engine>
auto TransformerBlock<T>::create(
    const Engine& engine, std::size_t embed_dim, std::size_t heads, std::size_t hidden_dim,
    std::mt19937_64& rng
) -> EngineResult<TransformerBlock> {
    if (embed_dim == 0 || heads == 0 || embed_dim % heads != 0 || hidden_dim == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    // 先检查最大的两种权重，避免尺寸错误时已分配部分参数或消耗随机数。
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(T);
    if (embed_dim > limit / 3 / embed_dim || hidden_dim > limit / embed_dim) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    auto first = Norm::create(engine, embed_dim);
    if (!first) {
        return std::unexpected(first.error());
    }
    auto attention = Attention::create(engine, embed_dim, heads, rng);
    if (!attention) {
        return std::unexpected(attention.error());
    }
    auto second = Norm::create(engine, embed_dim);
    if (!second) {
        return std::unexpected(second.error());
    }
    auto ffn = FFN::create(engine, embed_dim, hidden_dim, rng);
    if (!ffn) {
        return std::unexpected(ffn.error());
    }
    return TransformerBlock(std::move(*first), std::move(*attention), std::move(*second), std::move(*ffn));
}

template<TrainingValue T>
std::size_t TransformerBlock<T>::embed_dim() const noexcept {
    return attention_.embed_dim();
}

template<TrainingValue T>
std::size_t TransformerBlock<T>::num_heads() const noexcept {
    return attention_.num_heads();
}

template<TrainingValue T>
std::size_t TransformerBlock<T>::hidden_dim() const noexcept {
    return ffn_.hidden_dim();
}

template<TrainingValue T>
template<detail::BindsParameters<T> Engine>
auto TransformerBlock<T>::make_parameters(const Engine& engine) const -> EngineResult<Parameters> {
    return collect_parameters<Parameter<T>>([&](const auto& layer) { return layer.make_parameters(engine); });
}

template<TrainingValue T>
template<detail::ChecksMatrix<T> Engine>
EngineResult<std::array<Tensor<T>, 12>> TransformerBlock<T>::parameter_values(const Engine& engine) const {
    return collect_parameters<Tensor<T>>([&]<typename Layer>(const Layer& layer) {
        if constexpr (std::same_as<Layer, Norm>) {
            return detail::parameter_values(engine, layer.gamma(), layer.beta());
        } else {
            return layer.parameter_values(engine);
        }
    });
}

template<TrainingValue T>
template<typename U, typename Collect>
EngineResult<std::array<U, 12>> TransformerBlock<T>::collect_parameters(Collect&& collect) const {
    if (embed_dim() == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto first = collect(first_);
    if (!first) {
        return std::unexpected(first.error());
    }
    auto attention = collect(attention_);
    if (!attention) {
        return std::unexpected(attention.error());
    }
    auto second = collect(second_);
    if (!second) {
        return std::unexpected(second.error());
    }
    auto ffn = collect(ffn_);
    if (!ffn) {
        return std::unexpected(ffn.error());
    }
    return detail::block_parameters(*first, *attention, *second, *ffn);
}

template<TrainingValue T>
template<detail::TransformerForward<T> Engine>
EngineResult<Tensor<T>> TransformerBlock<T>::forward(const Engine& engine, const Tensor<T>& input) const {
    if (auto status = detail::check_sequence_input(engine, input, embed_dim(), true); !status) {
        return std::unexpected(status.error());
    }
    const auto residual = [&](const Norm& norm, const auto& branch, const Tensor<T>& x) -> EngineResult<Tensor<T>> {
        auto normalized = norm.forward(engine, x);
        if (!normalized) {
            return std::unexpected(normalized.error());
        }
        auto y = branch.forward(engine, *normalized);
        if (!y) {
            return y;
        }
        if (auto status = engine.add_inplace(*y, x); !status) {
            return std::unexpected(status.error());
        }
        return y;
    };
    auto hidden = residual(first_, attention_, input);
    if (!hidden) {
        return hidden;
    }
    return residual(second_, ffn_, *hidden);
}

template<TrainingValue T>
template<detail::TransformerForward<T> Engine>
requires detail::LayerNormTrain<Engine, T>
auto TransformerBlock<T>::forward_train(const Engine& engine, const Tensor<T>& input) const -> EngineResult<TrainingPass> {
    if (auto status = detail::check_sequence_input(engine, input, embed_dim(), true); !status) {
        return std::unexpected(status.error());
    }
    auto first = first_.forward_train(engine, input);
    if (!first) {
        return std::unexpected(first.error());
    }
    auto attention = attention_.forward_train(engine, first->output);
    if (!attention) {
        return std::unexpected(attention.error());
    }
    // 注意力反向使用合头缓存。残差张量仅需保留到第二次加法结束。
    auto hidden = std::move(attention->output);
    if (auto status = engine.add_inplace(hidden, input); !status) {
        return std::unexpected(status.error());
    }
    auto second = second_.forward_train(engine, hidden);
    if (!second) {
        return std::unexpected(second.error());
    }
    auto ffn = ffn_.forward_train(engine, second->output);
    if (!ffn) {
        return std::unexpected(ffn.error());
    }
    if (auto status = engine.add_inplace(ffn->output, hidden); !status) {
        return std::unexpected(status.error());
    }
    return TrainingPass(std::move(*first), std::move(*attention), std::move(*second), std::move(*ffn));
}

template<TrainingValue T>
template<detail::TransformerBackward<T> Engine>
auto TransformerBlock<T>::backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const -> EngineResult<Gradients> {
    // 子层校验记录归属和梯度形状。每条支路先通过归一化反向，再加上直连梯度。
    auto ffn = ffn_.backward(engine, pass.ffn_, dy);
    if (!ffn) {
        return std::unexpected(ffn.error());
    }
    auto second = second_.backward(engine, pass.second_, ffn->dx);
    if (!second) {
        return std::unexpected(second.error());
    }
    if (auto status = engine.add_inplace(second->dx, dy); !status) {
        return std::unexpected(status.error());
    }
    auto attention = attention_.backward(engine, pass.attention_, second->dx);
    if (!attention) {
        return std::unexpected(attention.error());
    }
    auto first = first_.backward(engine, pass.first_, attention->dx);
    if (!first) {
        return std::unexpected(first.error());
    }
    if (auto status = engine.add_inplace(first->dx, second->dx); !status) {
        return std::unexpected(status.error());
    }
    return Gradients{std::move(first->dx), detail::block_parameters(first->dparams, attention->dparams, second->dparams, ffn->dparams)};
}

} // namespace neuralforge
