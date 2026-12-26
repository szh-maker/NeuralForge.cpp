#pragma once

#include <concepts>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept SoftmaxForward = requires(const E& engine, const Tensor<T>& x) {
    { engine.normalized_exp_columns(x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept SoftmaxBackward = requires(const E& engine, const Tensor<T>& x) {
    { engine.normalized_exp_columns_backward(x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

} // namespace detail

// 每列为一个样本，输入、输出和梯度的形状均为 [classes, batch_size]。
template<TrainingValue T>
class Softmax {
public:
    using value_type = T;

    // 逐列计算 P = exp(X - max(X)) / sum(exp(X - max(X)))。类别数须大于零。
    template<detail::SoftmaxForward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<T>& input) const;

    // input 是前向输入 X，dy 是对概率 P 的梯度。逐列计算 dX = P * (dy - dot(P, dy))。
    template<detail::SoftmaxBackward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> backward(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy) const;
};

template<TrainingValue T>
template<detail::SoftmaxForward<T> Engine>
EngineResult<Tensor<T>> Softmax<T>::forward(const Engine& engine, const Tensor<T>& input) const {
    return engine.normalized_exp_columns(input);
}

template<TrainingValue T>
template<detail::SoftmaxBackward<T> Engine>
EngineResult<Tensor<T>> Softmax<T>::backward(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy) const {
    return engine.normalized_exp_columns_backward(input, dy);
}

} // namespace neuralforge
