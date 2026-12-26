#pragma once

#include <concepts>
#include <cstddef>
#include <expected>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T, typename Target>
concept CrossEntropyForward = requires(const E& engine, const Tensor<T>& x, const Tensor<Target>& y, std::size_t n) {
    { engine.negative_log_softmax_sum(x, y, n) } -> std::same_as<EngineResult<accumulator_t<T>>>;
};

template<typename E, typename T, typename Target>
concept CrossEntropyBackward = requires(const E& engine, const Tensor<T>& x, const Tensor<Target>& y, std::size_t n) {
    { engine.normalized_exp_difference(x, y, n) } -> std::same_as<EngineResult<Tensor<T>>>;
};

} // namespace detail

// 多分类交叉熵。logits 为未归一化的 [classes, batch_size] 得分。
// target 为 [1, batch_size] 的整数类别索引，或与 logits 同形同类型的逐列概率分布。
// 空类别或空批次返回 empty_reduction，越界类别及无效的概率分布返回 invalid_argument。
template<TrainingValue T>
class CrossEntropyLoss {
public:
    using scalar_type = accumulator_t<T>;

    // L = -sum(target * log_softmax(logits)) / batch_size，类别从零开始。
    template<typename Engine, TrainingTarget<T> Target>
    requires detail::CrossEntropyForward<Engine, T, Target>
    [[nodiscard]] EngineResult<scalar_type> forward(const Engine& engine, const Tensor<T>& logits, const Tensor<Target>& target) const;

    // 对每列和为 1 的标签，dX = (softmax(logits) - target) / batch_size。
    template<typename Engine, TrainingTarget<T> Target>
    requires detail::CrossEntropyBackward<Engine, T, Target>
    [[nodiscard]] EngineResult<Tensor<T>> backward(const Engine& engine, const Tensor<T>& logits, const Tensor<Target>& target) const;

private:
    [[nodiscard]] static EngineResult<std::size_t> batch_size(const Tensor<T>& logits) noexcept;
};

template<TrainingValue T>
EngineResult<std::size_t> CrossEntropyLoss<T>::batch_size(const Tensor<T>& logits) noexcept {
    if (!logits.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_tensor});
    }
    const auto& shape = logits.layout().shape();
    if (shape.rank() != 2) {
        return std::unexpected(EngineError{EngineErrorCode::layout_error, LayoutError::rank_mismatch});
    }
    if (shape.empty()) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    return shape.dimensions()[1];
}

template<TrainingValue T>
template<typename Engine, TrainingTarget<T> Target>
requires detail::CrossEntropyForward<Engine, T, Target>
EngineResult<accumulator_t<T>> CrossEntropyLoss<T>::forward(const Engine& engine, const Tensor<T>& logits, const Tensor<Target>& target) const {
    const auto count = batch_size(logits);
    if (!count) {
        return std::unexpected(count.error());
    }
    return engine.negative_log_softmax_sum(logits, target, *count);
}

template<TrainingValue T>
template<typename Engine, TrainingTarget<T> Target>
requires detail::CrossEntropyBackward<Engine, T, Target>
EngineResult<Tensor<T>> CrossEntropyLoss<T>::backward(const Engine& engine, const Tensor<T>& logits, const Tensor<Target>& target) const {
    const auto count = batch_size(logits);
    if (!count) {
        return std::unexpected(count.error());
    }
    return engine.normalized_exp_difference(logits, target, *count);
}

} // namespace neuralforge
