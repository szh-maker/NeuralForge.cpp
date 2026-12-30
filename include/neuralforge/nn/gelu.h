#pragma once

#include <concepts>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept GeluForward = requires(const E& engine, const Tensor<T>& x) {
    { engine.gelu(x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept GeluBackward = requires(const E& engine, const Tensor<T>& x) {
    { engine.gelu_backward(x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

} // namespace detail

// 逐元素 GELU，输入、输出和梯度均为同形二维矩阵。
// 支持空矩阵和非连续视图。结果使用独立的连续存储，错误由引擎返回。
template<TrainingValue T>
class GELU {
public:
    using value_type = T;

    // Y = X/2 * (1 + tanh(sqrt(2/pi) * (X + 0.044715 * X^3)))。
    template<detail::GeluForward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<T>& input) const;

    // input 须保留前向输入 X。X 为 NaN 时传播 NaN，导数为零时直接写零，即使 dY 非有限。
    template<detail::GeluBackward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> backward(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy) const;
};

template<TrainingValue T>
template<detail::GeluForward<T> Engine>
EngineResult<Tensor<T>> GELU<T>::forward(const Engine& engine, const Tensor<T>& input) const {
    return engine.gelu(input);
}

template<TrainingValue T>
template<detail::GeluBackward<T> Engine>
EngineResult<Tensor<T>> GELU<T>::backward(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy) const {
    return engine.gelu_backward(input, dy);
}

} // namespace neuralforge
