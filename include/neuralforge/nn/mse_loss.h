#pragma once

#include <concepts>
#include <cstddef>
#include <expected>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept MSEForward = requires(const E& engine, const Tensor<T>& x, std::size_t n) {
    { engine.squared_distance(x, x, n) } -> std::same_as<EngineResult<accumulator_t<T>>>;
};

template<typename E, typename T>
concept MSEBackward = requires(const E& engine, const Tensor<T>& x, accumulator_t<T> scale) {
    { engine.scaled_difference(x, x, scale) } -> std::same_as<EngineResult<Tensor<T>>>;
};

} // namespace detail

// 均方误差损失，按全部输出元素取平均
template<TrainingValue T>
class MSELoss {
public:
    using scalar_type = accumulator_t<T>;

    // 输入为同形的非空二维张量，N 为全部输出元素数。
    // L = sum((pred - target)^2) / N
    template<detail::MSEForward<T> Engine>
    [[nodiscard]] EngineResult<scalar_type> forward(const Engine& engine, const Tensor<T>& pred, const Tensor<T>& target) const;

    // dY = 2 * (pred - target) / N
    template<detail::MSEBackward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> backward(const Engine& engine, const Tensor<T>& pred, const Tensor<T>& target) const;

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
template<detail::MSEForward<T> Engine>
EngineResult<accumulator_t<T>> MSELoss<T>::forward(const Engine& engine, const Tensor<T>& pred, const Tensor<T>& target) const {
    const auto n = count(pred);
    if (!n) {
        return std::unexpected(n.error());
    }

    // 在引擎内部完成平均，避免平方和先转换到返回类型时溢出。
    return engine.squared_distance(pred, target, *n);
}

template<TrainingValue T>
template<detail::MSEBackward<T> Engine>
EngineResult<Tensor<T>> MSELoss<T>::backward(const Engine& engine, const Tensor<T>& pred, const Tensor<T>& target) const {
    const auto n = count(pred);
    if (!n) {
        return std::unexpected(n.error());
    }

    return engine.scaled_difference(pred, target, scalar_type{2} / static_cast<scalar_type>(*n));
}

} // namespace neuralforge
