#pragma once

#include <cstddef>
#include <expected>
#include <limits>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/tensor_layout.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

// 单标签分类准确率。scores 为 [classes, batch] 的原始得分或概率。
// target 可以是 [1, batch] 的整数类别，或与 scores 同形的概率分布。
template<TrainingValue T>
class Accuracy {
public:
    // 独立计算一批样本的正确率，不读取或修改累计状态。
    template<typename Engine, TrainingTarget<T> Target>
    requires detail::CountsCorrect<Engine, T, Target>
    [[nodiscard]] EngineResult<double> forward(const Engine& engine, const Tensor<T>& scores, const Tensor<Target>& target) const;

    // 按样本累计。重置前各批类别数须相同，失败时保留原有计数。
    template<typename Engine, TrainingTarget<T> Target>
    requires detail::CountsCorrect<Engine, T, Target>
    [[nodiscard]] EngineResult<void> update(const Engine& engine, const Tensor<T>& scores, const Tensor<Target>& target);

    // 复用已计算的正确数，从同形梯度取得类别数和样本数，不读取梯度数据。
    [[nodiscard]] EngineResult<void> update(const ClassificationBatch<T>& batch) noexcept;

    // 返回累计正确数除以样本总数。尚无样本时返回 empty_reduction。
    [[nodiscard]] EngineResult<double> compute() const noexcept;
    [[nodiscard]] std::size_t correct() const noexcept;
    [[nodiscard]] std::size_t total() const noexcept;
    void reset() noexcept;

private:
    [[nodiscard]] EngineResult<void> accumulate(const Tensor<T>& matrix, std::size_t correct) noexcept;

    std::size_t classes_{};
    std::size_t correct_{};
    std::size_t total_{};
};

template<TrainingValue T>
template<typename Engine, TrainingTarget<T> Target>
requires detail::CountsCorrect<Engine, T, Target>
EngineResult<double> Accuracy<T>::forward(const Engine& engine, const Tensor<T>& scores, const Tensor<Target>& target) const {
    Accuracy batch;
    if (auto status = batch.update(engine, scores, target); !status) {
        return std::unexpected(status.error());
    }
    return batch.compute();
}

template<TrainingValue T>
template<typename Engine, TrainingTarget<T> Target>
requires detail::CountsCorrect<Engine, T, Target>
EngineResult<void> Accuracy<T>::update(const Engine& engine, const Tensor<T>& scores, const Tensor<Target>& target) {
    const auto count = engine.count_correct(scores, target);
    if (!count) {
        return std::unexpected(count.error());
    }
    return accumulate(scores, *count);
}

template<TrainingValue T>
EngineResult<void> Accuracy<T>::update(const ClassificationBatch<T>& batch) noexcept {
    return accumulate(batch.gradient, batch.correct);
}

template<TrainingValue T>
EngineResult<void> Accuracy<T>::accumulate(const Tensor<T>& matrix, std::size_t correct) noexcept {
    if (!matrix.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_tensor});
    }
    const auto dims = matrix.layout().shape().dimensions();
    if (dims.size() != 2) {
        return std::unexpected(EngineError{EngineErrorCode::layout_error, LayoutError::rank_mismatch});
    }
    if (dims[0] == 0 || dims[1] == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    if (correct > dims[1]) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (classes_ != 0 && classes_ != dims[0]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (dims[1] > std::numeric_limits<std::size_t>::max() - total_) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    classes_ = dims[0];
    correct_ += correct;
    total_ += dims[1];
    return {};
}

template<TrainingValue T>
EngineResult<double> Accuracy<T>::compute() const noexcept {
    if (total_ == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    return static_cast<double>(correct_) / static_cast<double>(total_);
}

template<TrainingValue T>
std::size_t Accuracy<T>::correct() const noexcept {
    return correct_;
}

template<TrainingValue T>
std::size_t Accuracy<T>::total() const noexcept {
    return total_;
}

template<TrainingValue T>
void Accuracy<T>::reset() noexcept {
    classes_ = 0;
    correct_ = 0;
    total_ = 0;
}

} // namespace neuralforge
