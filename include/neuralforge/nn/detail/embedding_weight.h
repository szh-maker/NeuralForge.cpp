#pragma once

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

namespace neuralforge::detail {

// 查表与词表投影共用 [V,C] 权重约定。每个层实例持有独立的训练记录标识。
template<TrainingValue T, GeneratesTensor<T> Engine>
[[nodiscard]] EngineResult<std::shared_ptr<const Tensor<T>>> initialize_embedding_weight(const Engine& engine, std::size_t num_embeddings, std::size_t embed_dim, std::mt19937_64& rng) {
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
        return std::make_shared<const Tensor<T>>(std::move(*table));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T, ChecksMatrix<T> Engine>
[[nodiscard]] EngineResult<std::shared_ptr<const Tensor<T>>> share_embedding_weight(const Engine& engine, const Tensor<T>& weight) {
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
        return std::make_shared<const Tensor<T>>(weight);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

} // namespace neuralforge::detail
