#pragma once

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <expected>
#include <memory>
#include <random>
#include <type_traits>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/detail/embedding_weight.h>
#include <neuralforge/nn/detail/sequence.h>
#include <neuralforge/nn/embedding.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/parameter.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept LMHeadProjection = SequenceViews<E, T> && requires(const E& engine, const Tensor<T>& x) {
    { engine.transpose_view(x) } -> std::same_as<EngineResult<Tensor<T>>>;
    { engine.matmul(x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

} // namespace detail

// 无偏置词表投影。连续输入 [B,T,C] 乘以权重 [V,C] 的转置，输出连续原始得分 [B,T,V]。
// B 或 T 可以为零。归一化与损失由调用方处理。
template<TrainingValue T>
class LMHead {
public:
    using value_type = T;
    using Parameters = std::array<Parameter<T>, 1>;

    struct Gradients {
        Tensor<T> dx;  // [B,T,C]
        Tensor<T> dw;  // [V,C]，仅包含投影分支的贡献
    };

    class TrainingPass {
    public:
        TrainingPass(TrainingPass&&) noexcept = default;
        TrainingPass& operator=(TrainingPass&&) noexcept = default;

        Tensor<T> output;

    private:
        friend class LMHead;
        TrainingPass(Tensor<T> result, Tensor<T> tokens, std::shared_ptr<const Tensor<T>> owner) noexcept;

        Tensor<T> tokens_;
        std::shared_ptr<const Tensor<T>> owner_;
        std::size_t batch_, length_;
    };

    // 独立参数，V 与 C 必须为正。初始化分布与 Embedding 相同。
    template<detail::LMHeadProjection<T> Engine>
    requires detail::GeneratesTensor<Engine, T>
    [[nodiscard]] static EngineResult<LMHead> create(const Engine& engine, std::size_t vocab_size, std::size_t embed_dim, std::mt19937_64& rng = default_initializer_rng());

    // 绑定已有的非空连续矩阵，允许非零偏移。与词嵌入共享参数时使用 tie。
    template<detail::LMHeadProjection<T> Engine>
    requires detail::ChecksMatrix<Engine, T>
    [[nodiscard]] static EngineResult<LMHead> create(const Engine& engine, const Tensor<T>& weight);

    // 共享词嵌入的存储，由 Embedding 注册唯一的参数和梯度缓冲。
    template<detail::LMHeadProjection<T> Engine>
    requires detail::ChecksMatrix<Engine, T>
    [[nodiscard]] static EngineResult<LMHead> tie(const Engine& engine, const Embedding<T>& embedding);

    [[nodiscard]] std::size_t vocab_size() const noexcept;
    [[nodiscard]] std::size_t embed_dim() const noexcept;
    [[nodiscard]] bool tied() const noexcept;
    [[nodiscard]] const Tensor<T>& weight() const & noexcept;
    const Tensor<T>& weight() const && = delete;

    // 共享模式返回 invalid_argument，避免为同一张表重复分配梯度或执行更新。
    template<typename Engine>
    requires detail::CreatesZeros<Engine, T> && detail::ChecksMatrix<Engine, T>
    [[nodiscard]] EngineResult<Parameters> make_parameters(const Engine& engine) const;

    template<detail::LMHeadProjection<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<T>& input) const;

    // 训练记录保留输入视图。反向结束前保持输入和权重不变，可以先移走 output。
    template<detail::LMHeadProjection<T> Engine>
    [[nodiscard]] EngineResult<TrainingPass> forward_train(const Engine& engine, const Tensor<T>& input) const;

    // dy 必须与原输出同形，批次和序列轴分别校验。
    template<detail::LMHeadProjection<T> Engine>
    [[nodiscard]] EngineResult<Gradients> backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const;

    // 为 CrossEntropyLoss 提供共享存储的 [V,B*T] 视图，第 b*T+t 列对应位置 (b,t)。
    template<detail::LMHeadProjection<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> logits_view(const Engine& engine, const Tensor<T>& output) const;

    // 直接接收损失函数返回的 [V,B*T] 梯度，允许非连续的矩阵视图。
    template<detail::LMHeadProjection<T> Engine>
    [[nodiscard]] EngineResult<Gradients> backward_columns(const Engine& engine, const TrainingPass& pass, const Tensor<T>& gradient) const;

private:
    LMHead(std::shared_ptr<const Tensor<T>> weight, bool tied) noexcept;

    template<bool Training, typename Engine>
    [[nodiscard]] EngineResult<std::conditional_t<Training, TrainingPass, Tensor<T>>> run_forward(const Engine& engine, const Tensor<T>& input) const;

    template<typename Engine>
    [[nodiscard]] EngineResult<Gradients> project_gradients(const Engine& engine, const TrainingPass& pass, const Tensor<T>& rows, const Tensor<T>& columns) const;

    std::shared_ptr<const Tensor<T>> weight_;
    bool tied_;
};

template<TrainingValue T>
LMHead<T>::TrainingPass::TrainingPass(Tensor<T> result, Tensor<T> tokens, std::shared_ptr<const Tensor<T>> owner) noexcept
    : output(std::move(result)), tokens_(std::move(tokens)), owner_(std::move(owner)),
      batch_(output.layout().shape().dimensions()[0]), length_(output.layout().shape().dimensions()[1]) {}

template<TrainingValue T>
LMHead<T>::LMHead(std::shared_ptr<const Tensor<T>> weight, bool tied) noexcept : weight_(std::move(weight)), tied_(tied) {}

template<TrainingValue T>
template<detail::LMHeadProjection<T> Engine>
requires detail::GeneratesTensor<Engine, T>
auto LMHead<T>::create(const Engine& engine, std::size_t vocab_size, std::size_t embed_dim, std::mt19937_64& rng) -> EngineResult<LMHead> {
    auto table = detail::initialize_embedding_weight<T>(engine, vocab_size, embed_dim, rng);
    if (!table) {
        return std::unexpected(table.error());
    }
    return LMHead(std::move(*table), false);
}

template<TrainingValue T>
template<detail::LMHeadProjection<T> Engine>
requires detail::ChecksMatrix<Engine, T>
auto LMHead<T>::create(const Engine& engine, const Tensor<T>& weight) -> EngineResult<LMHead> {
    auto table = detail::share_embedding_weight(engine, weight);
    if (!table) {
        return std::unexpected(table.error());
    }
    return LMHead(std::move(*table), false);
}

template<TrainingValue T>
template<detail::LMHeadProjection<T> Engine>
requires detail::ChecksMatrix<Engine, T>
auto LMHead<T>::tie(const Engine& engine, const Embedding<T>& embedding) -> EngineResult<LMHead> {
    if (embedding.num_embeddings() == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto table = detail::share_embedding_weight(engine, embedding.weight());
    if (!table) {
        return std::unexpected(table.error());
    }
    return LMHead(std::move(*table), true);
}

template<TrainingValue T>
std::size_t LMHead<T>::vocab_size() const noexcept {
    return weight_ ? weight_->layout().shape().dimensions()[0] : 0;
}

template<TrainingValue T>
std::size_t LMHead<T>::embed_dim() const noexcept {
    return weight_ ? weight_->layout().shape().dimensions()[1] : 0;
}

template<TrainingValue T>
bool LMHead<T>::tied() const noexcept {
    return weight_ && tied_;
}

template<TrainingValue T>
const Tensor<T>& LMHead<T>::weight() const & noexcept {
    assert(weight_);
    return *weight_;
}

template<TrainingValue T>
template<typename Engine>
requires detail::CreatesZeros<Engine, T> && detail::ChecksMatrix<Engine, T>
auto LMHead<T>::make_parameters(const Engine& engine) const -> EngineResult<Parameters> {
    if (!weight_ || tied_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto param = Parameter<T>::from_matrix(engine, *weight_);
    if (!param) {
        return std::unexpected(param.error());
    }
    return Parameters{std::move(*param)};
}

template<TrainingValue T>
template<detail::LMHeadProjection<T> Engine>
EngineResult<Tensor<T>> LMHead<T>::forward(const Engine& engine, const Tensor<T>& input) const {
    return run_forward<false>(engine, input);
}

template<TrainingValue T>
template<detail::LMHeadProjection<T> Engine>
auto LMHead<T>::forward_train(const Engine& engine, const Tensor<T>& input) const -> EngineResult<TrainingPass> {
    return run_forward<true>(engine, input);
}

template<TrainingValue T>
template<bool Training, typename Engine>
auto LMHead<T>::run_forward(const Engine& engine, const Tensor<T>& input) const -> EngineResult<std::conditional_t<Training, TrainingPass, Tensor<T>>> {
    auto tokens = detail::token_rows(engine, input, embed_dim(), false);
    if (!tokens) {
        return std::unexpected(tokens.error());
    }
    auto transposed = engine.transpose_view(*weight_);
    if (!transposed) {
        return std::unexpected(transposed.error());
    }
    auto logits = engine.matmul(*tokens, *transposed);
    if (!logits) {
        return std::unexpected(logits.error());
    }
    const auto dims = input.layout().shape().dimensions();
    auto output = detail::sequence_view(engine, *logits, {dims[0], dims[1], vocab_size()});
    if (!output) {
        return std::unexpected(output.error());
    }
    if constexpr (Training) {
        return TrainingPass(std::move(*output), std::move(*tokens), weight_);
    } else {
        return output;
    }
}

template<TrainingValue T>
template<detail::LMHeadProjection<T> Engine>
EngineResult<Tensor<T>> LMHead<T>::logits_view(const Engine& engine, const Tensor<T>& output) const {
    auto rows = detail::token_rows(engine, output, vocab_size(), false);
    if (!rows) {
        return std::unexpected(rows.error());
    }
    if (auto status = engine.check_compute_input(*weight_, 2); !status) {
        return std::unexpected(status.error());
    }
    return engine.transpose_view(*rows);
}

template<TrainingValue T>
template<detail::LMHeadProjection<T> Engine>
auto LMHead<T>::backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const -> EngineResult<Gradients> {
    if (!weight_ || pass.owner_ != weight_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto rows = detail::token_rows(engine, dy, vocab_size(), false);
    if (!rows) {
        return std::unexpected(rows.error());
    }
    const auto dims = dy.layout().shape().dimensions();
    if (dims[0] != pass.batch_ || dims[1] != pass.length_) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    auto columns = engine.transpose_view(*rows);
    if (!columns) {
        return std::unexpected(columns.error());
    }
    return project_gradients(engine, pass, *rows, *columns);
}

template<TrainingValue T>
template<detail::LMHeadProjection<T> Engine>
auto LMHead<T>::backward_columns(const Engine& engine, const TrainingPass& pass, const Tensor<T>& gradient) const -> EngineResult<Gradients> {
    if (!weight_ || pass.owner_ != weight_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (auto status = engine.check_compute_input(gradient, 2); !status) {
        return std::unexpected(status.error());
    }
    const auto dims = gradient.layout().shape().dimensions();
    if (dims[0] != vocab_size() || dims[1] != pass.tokens_.layout().shape().dimensions()[0]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    auto rows = engine.transpose_view(gradient);
    if (!rows) {
        return std::unexpected(rows.error());
    }
    return project_gradients(engine, pass, *rows, gradient);
}

template<TrainingValue T>
template<typename Engine>
auto LMHead<T>::project_gradients(const Engine& engine, const TrainingPass& pass, const Tensor<T>& rows, const Tensor<T>& columns) const -> EngineResult<Gradients> {
    // dX = dY W，dW = dYᵀ X。两种入口只交换行列视图，不复制词表大小的梯度。
    auto dx = engine.matmul(rows, *weight_);
    if (!dx) {
        return std::unexpected(dx.error());
    }
    auto dw = engine.matmul(columns, pass.tokens_);
    if (!dw) {
        return std::unexpected(dw.error());
    }
    auto output = detail::sequence_view(engine, *dx, {pass.batch_, pass.length_, embed_dim()});
    if (!output) {
        return std::unexpected(output.error());
    }
    return Gradients{std::move(*output), std::move(*dw)};
}

} // namespace neuralforge
