#pragma once

#include <concepts>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept SelectsPositive = requires(const E& engine, const Tensor<T>& x) {
    { engine.where_positive(x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

} // namespace detail

// 逐元素激活
// 输入和输出均为 [features, batch_size]
template<TrainingValue T>
class ReLU {
public:
    using value_type = T;

    // Y = max(0, X)，X 为 NaN 时传播 NaN
    template<detail::SelectsPositive<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<T>& input) const;

    // input 应保留前向传播时的输入值 X。
    // X > 0 时直接返回对应的 dY，X 为 NaN 时传播 NaN。
    // X <= 0 时 dX 为 +0，即使 dY 为 NaN 或无穷大。
    template<detail::SelectsPositive<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> backward(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy) const;
};

template<TrainingValue T>
template<detail::SelectsPositive<T> Engine>
EngineResult<Tensor<T>> ReLU<T>::forward(const Engine& engine, const Tensor<T>& input) const {
    return engine.where_positive(input, input);
}

template<TrainingValue T>
template<detail::SelectsPositive<T> Engine>
EngineResult<Tensor<T>> ReLU<T>::backward(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy) const {
    return engine.where_positive(input, dy);
}

} // namespace neuralforge
