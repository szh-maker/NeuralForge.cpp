#pragma once

#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T, typename Target>
concept CountsCorrect = requires(const E& engine, const Tensor<T>& x, const Tensor<Target>& y) {
    { engine.count_correct(x, y) } -> std::same_as<EngineResult<std::size_t>>;
};

} // namespace detail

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

    // 返回累计正确数除以样本总数。尚无样本时返回 empty_reduction。
    [[nodiscard]] EngineResult<double> compute() const noexcept;
    [[nodiscard]] std::size_t correct() const noexcept;
    [[nodiscard]] std::size_t total() const noexcept;
    void reset() noexcept;

private:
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
    const auto dims = scores.layout().shape().dimensions();
    if (classes_ != 0 && classes_ != dims[0]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (dims[1] > std::numeric_limits<std::size_t>::max() - total_) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    classes_ = dims[0];
    correct_ += *count;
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
