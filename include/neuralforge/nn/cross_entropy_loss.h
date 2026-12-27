#pragma once

#include <concepts>
#include <cstddef>
#include <expected>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/engine.h>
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

template<typename E, typename T, typename Target>
concept FusedCrossEntropy = requires(const E& engine, const Tensor<T>& x, const Tensor<Target>& y, std::size_t n) {
    { engine.log_softmax_batch(x, y, n) } -> std::same_as<EngineResult<ClassificationBatch<T>>>;
};

template<typename E, typename T, typename Target>
concept CrossEntropyBatch = FusedCrossEntropy<E, T, Target> ||
    (CrossEntropyForward<E, T, Target> && CountsCorrect<E, T, Target> && CrossEntropyBackward<E, T, Target>);

template<typename E, typename T, typename Target>
concept DeferredCrossEntropy = requires(const E& engine, const Tensor<T>& x, const Tensor<Target>& y) {
    { engine.enqueue_log_softmax_batch(x, y) } -> std::same_as<EngineResult<Tensor<T>>>;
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

    // 返回批平均损失、正确样本数和按批大小缩放的得分梯度。梯度与 logits 同形且存储独立。
    // 按 count_correct 的规则，任意列含 NaN、正无穷或全为负无穷时返回 invalid_argument。
    template<typename Engine, TrainingTarget<T> Target>
    requires detail::CrossEntropyBatch<Engine, T, Target>
    [[nodiscard]] EngineResult<ClassificationBatch<T>> forward_backward(const Engine& engine, const Tensor<T>& logits, const Tensor<Target>& target) const;

    // 在引擎的延迟统计作用域中计算同一批平均损失的梯度。损失和正确数由作用域汇总。
    template<typename Engine, TrainingTarget<T> Target>
    requires detail::DeferredCrossEntropy<Engine, T, Target>
    [[nodiscard]] EngineResult<Tensor<T>> backward_deferred(const Engine& engine, const Tensor<T>& logits, const Tensor<Target>& target) const;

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

template<TrainingValue T>
template<typename Engine, TrainingTarget<T> Target>
requires detail::CrossEntropyBatch<Engine, T, Target>
EngineResult<ClassificationBatch<T>> CrossEntropyLoss<T>::forward_backward(const Engine& engine, const Tensor<T>& logits, const Tensor<Target>& target) const {
    const auto count = batch_size(logits);
    if (!count) {
        return std::unexpected(count.error());
    }
    if constexpr (detail::FusedCrossEntropy<Engine, T, Target>) {
        return engine.log_softmax_batch(logits, target, *count);
    } else {
        // 先由梯度算子检查输出和工作区容量，避免提前遍历超大广播视图。
        auto gradient = engine.normalized_exp_difference(logits, target, *count);
        if (!gradient) {
            return std::unexpected(gradient.error());
        }
        const auto correct = engine.count_correct(logits, target);
        if (!correct) {
            return std::unexpected(correct.error());
        }
        const auto loss = engine.negative_log_softmax_sum(logits, target, *count);
        if (!loss) {
            return std::unexpected(loss.error());
        }
        return ClassificationBatch<T>{*loss, *correct, std::move(*gradient)};
    }
}

template<TrainingValue T>
template<typename Engine, TrainingTarget<T> Target>
requires detail::DeferredCrossEntropy<Engine, T, Target>
EngineResult<Tensor<T>> CrossEntropyLoss<T>::backward_deferred(const Engine& engine, const Tensor<T>& logits, const Tensor<Target>& target) const {
    return engine.enqueue_log_softmax_batch(logits, target);
}

} // namespace neuralforge
