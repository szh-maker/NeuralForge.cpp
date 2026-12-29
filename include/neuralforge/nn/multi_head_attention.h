#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <expected>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <type_traits>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/parameter.h>
#include <neuralforge/nn/scaled_dot_product_attention.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept AttentionViews = requires(const E& engine, const Tensor<T>& x, const Shape& shape) {
    { engine.reshape_view(x, shape) } -> std::same_as<EngineResult<Tensor<T>>>;
    { engine.permute_view(x, {0, 2, 1, 3}) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept MultiHeadForward = AttentionViews<E, T> && AttentionForward<E, T> && LinearRowsForward<E, T> &&
    requires(const E& engine, const Tensor<T>& x) {
        { engine.slice_view(x, 3, 0, 1) } -> std::same_as<EngineResult<Tensor<T>>>;
        { engine.merge_heads(x) } -> std::same_as<EngineResult<Tensor<T>>>;
    };

template<typename E, typename T>
concept MultiHeadBackward = AttentionViews<E, T> && AttentionBackward<E, T> && LinearBackward<E, T> &&
    requires(const E& engine, const Tensor<T>& x) {
        { engine.pack_qkv(x, x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
    };

template<typename Engine, typename T>
[[nodiscard]] EngineResult<Tensor<T>> attention_view(const Engine& engine, const Tensor<T>& input, std::initializer_list<std::size_t> dims) {
    const auto shape = Shape::create(dims);
    if (!shape) {
        return std::unexpected(EngineError{shape.error() == ShapeError::allocation_failure
            ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow});
    }
    return engine.reshape_view(input, *shape);
}

} // namespace detail

// 因果多头自注意力。输入、输出和上游梯度均为连续的 [B,T,C]，每头宽度 D = C / H。
// C 和 H 须为正且 C 能被 H 整除。T 为零返回 empty_reduction，B 为零保留空批次。
template<TrainingValue T>
class MultiHeadAttention {
    using Core = ScaledDotProductAttention<T>;

    struct Projections {
        Linear<T> qkv;
        Linear<T> output;
        std::size_t heads;
    };

public:
    using value_type = T;
    using Parameters = std::array<Parameter<T>, 4>;

    struct Gradients {
        Tensor<T> dx;
        std::array<Tensor<T>, 4> dparams;  // 与 make_parameters 的顺序一致。
    };

    class TrainingPass {
    public:
        TrainingPass(TrainingPass&&) noexcept = default;
        TrainingPass& operator=(TrainingPass&&) noexcept = default;

        Tensor<T> output;

    private:
        friend class MultiHeadAttention;
        TrainingPass(
            Tensor<T> y, std::shared_ptr<const Projections> owner, Tensor<T> tokens,
            typename Core::TrainingPass core, Tensor<T> merged
        ) noexcept;

        std::shared_ptr<const Projections> owner_;
        Tensor<T> tokens_;
        typename Core::TrainingPass core_;
        Tensor<T> merged_;
    };

    // 两次投影均用 Xavier 均匀权重和零偏置。
    template<typename Engine>
    requires detail::GeneratesTensor<Engine, T> && detail::CreatesZeros<Engine, T>
    [[nodiscard]] static EngineResult<MultiHeadAttention> create(const Engine& engine, std::size_t embed_dim, std::size_t heads, std::mt19937_64& rng = default_initializer_rng());

    // 共享已有参数。QKV 投影的输出按头排列，每个头内依次为 Q、K、V。
    template<detail::ChecksMatrix<T> Engine>
    [[nodiscard]] static EngineResult<MultiHeadAttention> create(const Engine& engine, const Linear<T>& qkv, const Linear<T>& output, std::size_t heads);

    [[nodiscard]] std::size_t embed_dim() const noexcept;
    [[nodiscard]] std::size_t num_heads() const noexcept;

    // 参数顺序为 QKV 权重、QKV 偏置、输出权重、输出偏置。值共享存储，须连续且互不重叠。
    template<detail::BindsParameters<T> Engine>
    [[nodiscard]] EngineResult<Parameters> make_parameters(const Engine& engine) const;

    template<detail::MultiHeadForward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<T>& input) const;

    // 训练记录与本层共享投影。反向结束前不得修改输入或参数。
    template<detail::MultiHeadForward<T> Engine>
    [[nodiscard]] EngineResult<TrainingPass> forward_train(const Engine& engine, const Tensor<T>& input) const;

    // 仅接受本层或共享副本的训练记录。返回独立的输入梯度和四个参数梯度。
    template<detail::MultiHeadBackward<T> Engine>
    [[nodiscard]] EngineResult<Gradients> backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const;

private:
    explicit MultiHeadAttention(std::shared_ptr<const Projections> projections) noexcept;

    [[nodiscard]] static EngineResult<void> check_dimensions(std::size_t width, std::size_t heads) noexcept;

    template<typename Engine>
    [[nodiscard]] EngineResult<Tensor<T>> flatten(const Engine& engine, const Tensor<T>& input) const;

    template<typename Engine>
    [[nodiscard]] EngineResult<std::array<Tensor<T>, 3>> project(const Engine& engine, const Tensor<T>& tokens, const Shape& shape) const;

    template<bool Training, typename Engine>
    [[nodiscard]] EngineResult<std::conditional_t<Training, TrainingPass, Tensor<T>>> run_forward(const Engine& engine, const Tensor<T>& input) const;

    template<typename Engine>
    [[nodiscard]] EngineResult<Tensor<T>> qkv_gradient(const Engine& engine, const TrainingPass& pass, Tensor<T> merged_gradient) const;

    std::shared_ptr<const Projections> projections_;
};

template<TrainingValue T>
MultiHeadAttention<T>::TrainingPass::TrainingPass(
    Tensor<T> y, std::shared_ptr<const Projections> owner, Tensor<T> tokens,
    typename Core::TrainingPass core, Tensor<T> merged
) noexcept : output(std::move(y)), owner_(std::move(owner)), tokens_(std::move(tokens)),
             core_(std::move(core)), merged_(std::move(merged)) {}

template<TrainingValue T>
MultiHeadAttention<T>::MultiHeadAttention(std::shared_ptr<const Projections> projections) noexcept
    : projections_(std::move(projections)) {}

template<TrainingValue T>
EngineResult<void> MultiHeadAttention<T>::check_dimensions(std::size_t width, std::size_t heads) noexcept {
    if (width == 0 || heads == 0 || width % heads != 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (width > std::numeric_limits<std::size_t>::max() / 3) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    return {};
}

template<TrainingValue T>
template<typename Engine>
requires detail::GeneratesTensor<Engine, T> && detail::CreatesZeros<Engine, T>
auto MultiHeadAttention<T>::create(const Engine& engine, std::size_t embed_dim, std::size_t heads, std::mt19937_64& rng) -> EngineResult<MultiHeadAttention> {
    if (auto status = check_dimensions(embed_dim, heads); !status) {
        return std::unexpected(status.error());
    }
    auto qkv = Linear<T>::create(engine, embed_dim, 3 * embed_dim, XavierUniform{}, Zeros{}, rng);
    if (!qkv) {
        return std::unexpected(qkv.error());
    }
    auto output = Linear<T>::create(engine, embed_dim, embed_dim, XavierUniform{}, Zeros{}, rng);
    if (!output) {
        return std::unexpected(output.error());
    }
    try {
        return MultiHeadAttention(std::make_shared<Projections>(std::move(*qkv), std::move(*output), heads));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<detail::ChecksMatrix<T> Engine>
auto MultiHeadAttention<T>::create(const Engine& engine, const Linear<T>& qkv, const Linear<T>& output, std::size_t heads) -> EngineResult<MultiHeadAttention> {
    for (const auto* p : {&qkv.weight(), &qkv.bias(), &output.weight(), &output.bias()}) {
        if (auto status = engine.check_matrix(*p); !status) {
            return std::unexpected(status.error());
        }
    }
    const auto w = qkv.weight().layout().shape().dimensions();
    const auto out = output.weight().layout().shape().dimensions();
    if (auto status = check_dimensions(w[1], heads); !status) {
        return std::unexpected(status.error());
    }
    if (w[0] != 3 * w[1] || out[0] != w[1] || out[1] != w[1]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    try {
        return MultiHeadAttention(std::make_shared<Projections>(qkv, output, heads));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
std::size_t MultiHeadAttention<T>::embed_dim() const noexcept {
    return projections_ ? projections_->output.weight().layout().shape().dimensions()[0] : 0;
}

template<TrainingValue T>
std::size_t MultiHeadAttention<T>::num_heads() const noexcept {
    return projections_ ? projections_->heads : 0;
}

template<TrainingValue T>
template<detail::BindsParameters<T> Engine>
auto MultiHeadAttention<T>::make_parameters(const Engine& engine) const -> EngineResult<Parameters> {
    if (!projections_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    const auto& qkv = projections_->qkv;
    const auto& output = projections_->output;
    for (const auto* a : {&qkv.weight(), &qkv.bias()}) {
        for (const auto* b : {&output.weight(), &output.bias()}) {
            if (auto status = engine.check_disjoint(*a, *b); !status) {
                return std::unexpected(status.error());
            }
        }
    }
    auto first = qkv.make_parameters(engine);
    if (!first) {
        return std::unexpected(first.error());
    }
    auto last = output.make_parameters(engine);
    if (!last) {
        return std::unexpected(last.error());
    }
    return Parameters{std::move((*first)[0]), std::move((*first)[1]), std::move((*last)[0]), std::move((*last)[1])};
}

template<TrainingValue T>
template<typename Engine>
EngineResult<Tensor<T>> MultiHeadAttention<T>::flatten(const Engine& engine, const Tensor<T>& input) const {
    if (!projections_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (auto status = engine.check_compute_input(input, 3); !status) {
        return std::unexpected(status.error());
    }
    const auto dims = input.layout().shape().dimensions();
    if (dims[2] != embed_dim()) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (dims[1] == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    if (!input.layout().is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }
    return detail::attention_view(engine, input, {dims[0] * dims[1], dims[2]});
}

template<TrainingValue T>
template<typename Engine>
EngineResult<std::array<Tensor<T>, 3>> MultiHeadAttention<T>::project(const Engine& engine, const Tensor<T>& tokens, const Shape& shape) const {
    const auto dims = shape.dimensions();
    const auto width = embed_dim() / num_heads();
    auto packed = projections_->qkv.forward_rows(engine, tokens);
    if (!packed) {
        return std::unexpected(packed.error());
    }
    auto heads = detail::attention_view(engine, *packed, {dims[0], dims[1], num_heads(), 3 * width});
    if (!heads) {
        return std::unexpected(heads.error());
    }
    auto view = engine.permute_view(*heads, {0, 2, 1, 3});
    if (!view) {
        return std::unexpected(view.error());
    }
    auto q = engine.slice_view(*view, 3, 0, width);
    auto k = engine.slice_view(*view, 3, width, width);
    auto v = engine.slice_view(*view, 3, 2 * width, width);
    if (!q || !k || !v) {
        return std::unexpected(!q ? q.error() : !k ? k.error() : v.error());
    }
    return std::array{std::move(*q), std::move(*k), std::move(*v)};
}

template<TrainingValue T>
template<detail::MultiHeadForward<T> Engine>
EngineResult<Tensor<T>> MultiHeadAttention<T>::forward(const Engine& engine, const Tensor<T>& input) const {
    return run_forward<false>(engine, input);
}

template<TrainingValue T>
template<detail::MultiHeadForward<T> Engine>
auto MultiHeadAttention<T>::forward_train(const Engine& engine, const Tensor<T>& input) const -> EngineResult<TrainingPass> {
    return run_forward<true>(engine, input);
}

template<TrainingValue T>
template<bool Training, typename Engine>
auto MultiHeadAttention<T>::run_forward(const Engine& engine, const Tensor<T>& input) const -> EngineResult<std::conditional_t<Training, TrainingPass, Tensor<T>>> {
    auto tokens = flatten(engine, input);
    if (!tokens) {
        return std::unexpected(tokens.error());
    }
    auto qkv = project(engine, *tokens, input.layout().shape());
    if (!qkv) {
        return std::unexpected(qkv.error());
    }
    const auto& [q, k, v] = *qkv;
    auto attention = [&] {
        if constexpr (Training) {
            return Core{}.forward_train(engine, q, k, v);
        } else {
            return Core{}.forward(engine, q, k, v);
        }
    }();
    if (!attention) {
        return std::unexpected(attention.error());
    }
    auto merged = [&] {
        if constexpr (Training) {
            // 反向仅需核心层的输入和概率，合头后即可释放分头输出。
            auto heads = std::move(attention->output);
            return engine.merge_heads(heads);
        } else {
            return engine.merge_heads(*attention);
        }
    }();
    if (!merged) {
        return std::unexpected(merged.error());
    }
    auto rows = engine.reshape_view(*merged, tokens->layout().shape());
    if (!rows) {
        return std::unexpected(rows.error());
    }
    auto projected = projections_->output.forward_rows(engine, *rows);
    if (!projected) {
        return std::unexpected(projected.error());
    }
    auto y = engine.reshape_view(*projected, input.layout().shape());
    if (!y) {
        return std::unexpected(y.error());
    }
    if constexpr (Training) {
        return TrainingPass(std::move(*y), projections_, std::move(*tokens), std::move(*attention), std::move(*merged));
    } else {
        return y;
    }
}

template<TrainingValue T>
template<typename Engine>
EngineResult<Tensor<T>> MultiHeadAttention<T>::qkv_gradient(const Engine& engine, const TrainingPass& pass, Tensor<T> merged_gradient) const {
    const auto dims = pass.merged_.layout().shape().dimensions();
    auto blocks = detail::attention_view(engine, merged_gradient, {dims[0], dims[1], num_heads(), embed_dim() / num_heads()});
    if (!blocks) {
        return std::unexpected(blocks.error());
    }
    auto heads = engine.permute_view(*blocks, {0, 2, 1, 3});
    if (!heads) {
        return std::unexpected(heads.error());
    }
    auto g = Core{}.backward(engine, pass.core_, *heads);
    if (!g) {
        return std::unexpected(g.error());
    }
    auto packed = engine.pack_qkv(g->dq, g->dk, g->dv);
    if (!packed) {
        return std::unexpected(packed.error());
    }
    return detail::attention_view(engine, *packed, {dims[0] * dims[1], 3 * embed_dim()});
}

template<TrainingValue T>
template<detail::MultiHeadBackward<T> Engine>
auto MultiHeadAttention<T>::backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const -> EngineResult<Gradients> {
    if (!projections_ || pass.owner_ != projections_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto rows = flatten(engine, dy);
    if (!rows) {
        return std::unexpected(rows.error());
    }
    if (dy.layout().shape() != pass.merged_.layout().shape()) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    auto merged = engine.reshape_view(pass.merged_, rows->layout().shape());
    if (!merged) {
        return std::unexpected(merged.error());
    }
    auto out = projections_->output.backward_rows(engine, *merged, *rows);
    if (!out) {
        return std::unexpected(out.error());
    }
    // 打包完成后释放合头梯度和 dQ、dK、dV 的引用，再分配 QKV 投影的参数梯度。
    auto delta = qkv_gradient(engine, pass, std::move(out->dx));
    if (!delta) {
        return std::unexpected(delta.error());
    }
    auto in = projections_->qkv.backward_rows(engine, pass.tokens_, *delta);
    if (!in) {
        return std::unexpected(in.error());
    }
    auto dx = engine.reshape_view(in->dx, dy.layout().shape());
    if (!dx) {
        return std::unexpected(dx.error());
    }
    return Gradients{std::move(*dx), {std::move(in->dw), std::move(in->db), std::move(out->dw), std::move(out->db)}};
}

} // namespace neuralforge
