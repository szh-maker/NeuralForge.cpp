#pragma once

#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <expected>
#include <memory>
#include <new>
#include <random>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/parameter.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T, typename Ids = Tensor<std::size_t>>
concept EmbeddingForward = requires(const E& engine, const Tensor<T>& weight, const Ids& ids) {
    { engine.embedding(weight, ids) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept EmbeddingTrain = EmbeddingForward<E, T, EmbeddingIds> && requires(const E& engine, const Tensor<T>& weight, const Tensor<std::size_t>& ids) {
    { engine.prepare_embedding_ids(weight, ids) } -> std::same_as<EngineResult<EmbeddingIds>>;
};

template<typename E, typename T>
concept EmbeddingBackward = requires(const E& engine, const Tensor<T>& weight, const EmbeddingIds& ids, const Tensor<T>& dy) {
    { engine.embedding_backward(weight, ids, dy) } -> std::same_as<EngineResult<Tensor<T>>>;
};

} // namespace detail

// 从可训练的 [V,C] 权重表中按连续 ID 矩阵 [B,T] 查行，输出连续 [B,T,C]。
// B 或 T 可以为零。每个 ID 必须在 [0,V) 内，越界返回 invalid_argument。
template<TrainingValue T>
class Embedding {
public:
    using value_type = T;
    using Parameters = std::array<Parameter<T>, 1>;

    class TrainingPass {
    public:
        TrainingPass(TrainingPass&&) noexcept = default;
        TrainingPass& operator=(TrainingPass&&) noexcept = default;

        Tensor<T> output;

    private:
        friend class Embedding;
        TrainingPass(Tensor<T> result, EmbeddingIds ids, std::shared_ptr<const Tensor<T>> owner) noexcept;

        EmbeddingIds ids_;
        std::shared_ptr<const Tensor<T>> owner_;
    };

    // V 和 C 均须为正。默认按均值 0、标准差 0.02 的正态分布初始化。
    template<detail::EmbeddingForward<T> Engine>
    requires detail::GeneratesTensor<Engine, T>
    [[nodiscard]] static EngineResult<Embedding> create(const Engine& engine, std::size_t num_embeddings, std::size_t embed_dim, std::mt19937_64& rng = default_initializer_rng());

    // 共享已有非空、连续的二维权重，允许非零偏移。
    template<detail::EmbeddingForward<T> Engine>
    requires detail::ChecksMatrix<Engine, T>
    [[nodiscard]] static EngineResult<Embedding> create(const Engine& engine, const Tensor<T>& weight);

    [[nodiscard]] std::size_t num_embeddings() const noexcept;
    [[nodiscard]] std::size_t embed_dim() const noexcept;
    [[nodiscard]] const Tensor<T>& weight() const & noexcept;
    const Tensor<T>& weight() const && = delete;

    template<typename Engine>
    requires detail::CreatesZeros<Engine, T> && detail::ChecksMatrix<Engine, T>
    [[nodiscard]] EngineResult<Parameters> make_parameters(const Engine& engine) const;

    template<typename Engine, detail::EmbeddingInput Ids>
    requires detail::EmbeddingForward<Engine, T, Ids>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Ids& ids) const;

    // 记录保存 ID 快照。调用方可以复用输入缓冲区，也可以移走 output。
    template<detail::EmbeddingTrain<T> Engine>
    [[nodiscard]] EngineResult<TrainingPass> forward_train(const Engine& engine, const Tensor<std::size_t>& ids) const;

    // 直接复用已校验的 ID，无需再次复制或读取原始张量。
    template<detail::EmbeddingForward<T, EmbeddingIds> Engine>
    [[nodiscard]] EngineResult<TrainingPass> forward_train(const Engine& engine, const EmbeddingIds& ids) const;

    // ID 为离散输入，仅返回 [V,C] 的权重梯度。重复 ID 对应的梯度相加，未使用的行为零。
    template<detail::EmbeddingBackward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const;

private:
    explicit Embedding(std::shared_ptr<const Tensor<T>> weight) noexcept;

    std::shared_ptr<const Tensor<T>> weight_;
};

template<TrainingValue T>
Embedding<T>::TrainingPass::TrainingPass(Tensor<T> result, EmbeddingIds ids, std::shared_ptr<const Tensor<T>> owner) noexcept
    : output(std::move(result)), ids_(std::move(ids)), owner_(std::move(owner)) {}

template<TrainingValue T>
Embedding<T>::Embedding(std::shared_ptr<const Tensor<T>> weight) noexcept : weight_(std::move(weight)) {}

template<TrainingValue T>
template<detail::EmbeddingForward<T> Engine>
requires detail::GeneratesTensor<Engine, T>
auto Embedding<T>::create(const Engine& engine, std::size_t num_embeddings, std::size_t embed_dim, std::mt19937_64& rng) -> EngineResult<Embedding> {
    if (num_embeddings == 0 || embed_dim == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    const auto shape = Shape::create({num_embeddings, embed_dim});
    if (!shape) {
        const auto code = shape.error() == ShapeError::allocation_failure ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    auto table = initialize<T>(engine, *shape, Normal{0., 0.02}, rng);
    if (!table) {
        return std::unexpected(table.error());
    }
    try {
        return Embedding(std::make_shared<Tensor<T>>(std::move(*table)));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<detail::EmbeddingForward<T> Engine>
requires detail::ChecksMatrix<Engine, T>
auto Embedding<T>::create(const Engine& engine, const Tensor<T>& weight) -> EngineResult<Embedding> {
    if (auto status = engine.check_matrix(weight); !status) {
        return std::unexpected(status.error());
    }
    if (weight.layout().shape().empty()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (!weight.layout().is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }
    try {
        return Embedding(std::make_shared<Tensor<T>>(weight));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
std::size_t Embedding<T>::num_embeddings() const noexcept {
    return weight_ ? weight_->layout().shape().dimensions()[0] : 0;
}

template<TrainingValue T>
std::size_t Embedding<T>::embed_dim() const noexcept {
    return weight_ ? weight_->layout().shape().dimensions()[1] : 0;
}

template<TrainingValue T>
const Tensor<T>& Embedding<T>::weight() const & noexcept {
    assert(weight_);
    return *weight_;
}

template<TrainingValue T>
template<typename Engine>
requires detail::CreatesZeros<Engine, T> && detail::ChecksMatrix<Engine, T>
auto Embedding<T>::make_parameters(const Engine& engine) const -> EngineResult<Parameters> {
    if (!weight_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto param = Parameter<T>::from_matrix(engine, *weight_);
    if (!param) {
        return std::unexpected(param.error());
    }
    return Parameters{std::move(*param)};
}

template<TrainingValue T>
template<typename Engine, detail::EmbeddingInput Ids>
requires detail::EmbeddingForward<Engine, T, Ids>
EngineResult<Tensor<T>> Embedding<T>::forward(const Engine& engine, const Ids& ids) const {
    if (!weight_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return engine.embedding(*weight_, ids);
}

template<TrainingValue T>
template<detail::EmbeddingTrain<T> Engine>
auto Embedding<T>::forward_train(const Engine& engine, const Tensor<std::size_t>& ids) const -> EngineResult<TrainingPass> {
    if (!weight_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto snapshot = engine.prepare_embedding_ids(*weight_, ids);
    if (!snapshot) {
        return std::unexpected(snapshot.error());
    }
    return forward_train(engine, *snapshot);
}

template<TrainingValue T>
template<detail::EmbeddingForward<T, EmbeddingIds> Engine>
auto Embedding<T>::forward_train(const Engine& engine, const EmbeddingIds& ids) const -> EngineResult<TrainingPass> {
    auto result = forward(engine, ids);
    if (!result) {
        return std::unexpected(result.error());
    }
    return TrainingPass(std::move(*result), ids, weight_);
}

template<TrainingValue T>
template<detail::EmbeddingBackward<T> Engine>
EngineResult<Tensor<T>> Embedding<T>::backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const {
    if (!weight_ || weight_ != pass.owner_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return engine.embedding_backward(*weight_, pass.ids_, dy);
}

} // namespace neuralforge
