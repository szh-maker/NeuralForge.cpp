#pragma once

#include <cstddef>
#include <expected>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

// 均方误差损失，按全部输出元素取平均
template<TrainingValue T>
class MSELoss {
public:
    using scalar_type = accumulator_t<T>;

    // 输入为同形的非空二维张量，N 为全部输出元素数。
    // L = sum((pred - target)^2) / N
    template<typename Engine>
    [[nodiscard]] EngineResult<scalar_type> forward(
        const Engine& engine, const Tensor<T>& pred, const Tensor<T>& target) const;

    // dY = 2 * (pred - target) / N
    template<typename Engine>
    [[nodiscard]] EngineResult<Tensor<T>> backward(
        const Engine& engine, const Tensor<T>& pred, const Tensor<T>& target) const;

private:
    [[nodiscard]] static EngineResult<std::size_t> count(const Tensor<T>& pred) noexcept;
};

template<TrainingValue T>
EngineResult<std::size_t> MSELoss<T>::count(const Tensor<T>& pred) noexcept {
    if (!pred.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_tensor});
    }

    const auto n = pred.layout().shape().numel();
    if (n == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }

    return n;
}

template<TrainingValue T>
template<typename Engine>
EngineResult<accumulator_t<T>> MSELoss<T>::forward(
    const Engine& engine, const Tensor<T>& pred, const Tensor<T>& target) const {
    const auto n = count(pred);
    if (!n) {
        return std::unexpected(n.error());
    }

    // 在引擎内部完成平均，避免平方和先转换到返回类型时溢出。
    return engine.squared_distance(pred, target, *n);
}

template<TrainingValue T>
template<typename Engine>
EngineResult<Tensor<T>> MSELoss<T>::backward(
    const Engine& engine, const Tensor<T>& pred, const Tensor<T>& target) const {
    const auto n = count(pred);
    if (!n) {
        return std::unexpected(n.error());
    }

    return engine.scaled_difference(pred, target, scalar_type{2} / static_cast<scalar_type>(*n));
}

} // namespace neuralforge
