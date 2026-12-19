#pragma once

#include <expected>
#include <new>
#include <random>
#include <span>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/initializer.h>

namespace neuralforge {

// 参数值和梯度各自持有独立存储。复制 Parameter 会共享这两块存储。
template<TrainingValue T>
class Parameter {
public:
    Parameter(const Parameter&) = default;
    Parameter(Parameter&&) noexcept = default;
    Parameter& operator=(Parameter other) noexcept;

    template<typename Engine>
    [[nodiscard]] static EngineResult<Parameter> from_host(
        const Engine& engine, const Shape& shape, std::span<const T> data);

    // 按策略创建参数值，并分配独立的零梯度。
    template<typename Engine, Initializer Policy>
    [[nodiscard]] static EngineResult<Parameter> initialize(
        const Engine& engine, const Shape& shape, Policy policy, std::mt19937_64& rng = default_initializer_rng());

    // 绑定已有矩阵的存储，更新要求参数值连续。每次调用创建新的梯度缓冲。
    template<typename Engine>
    [[nodiscard]] static EngineResult<Parameter> from_matrix(const Engine& engine, const Tensor<T>& value);

    [[nodiscard]] const Tensor<T>& value() const & noexcept;
    [[nodiscard]] const Tensor<T>& grad() const & noexcept;

    const Tensor<T>& value() const && = delete;
    const Tensor<T>& grad() const && = delete;

    // 原地累加一次反向传播产生的同形梯度。
    template<typename Engine>
    [[nodiscard]] EngineResult<void> accumulate_grad(const Engine& engine, const Tensor<T>& delta);

    template<typename Engine>
    [[nodiscard]] EngineResult<void> zero_grad(const Engine& engine);

    // 原地执行 value += scale * direction，保留已累加的梯度。
    template<typename Engine>
    [[nodiscard]] EngineResult<void> apply_update(
        const Engine& engine, const Tensor<T>& direction, accumulator_t<T> scale);

private:
    Parameter(Tensor<T> value, Tensor<T> grad) noexcept;

    template<typename Engine>
    static EngineResult<Parameter> with_zero_grad(const Engine& engine, Tensor<T> value);

    Tensor<T> value_;
    Tensor<T> grad_;
};

template<TrainingValue T>
Parameter<T>::Parameter(Tensor<T> value, Tensor<T> grad) noexcept
    : value_(std::move(value)), grad_(std::move(grad)) {}

template<TrainingValue T>
Parameter<T>& Parameter<T>::operator=(Parameter other) noexcept {
    value_.swap(other.value_);
    grad_.swap(other.grad_);
    return *this;
}

template<TrainingValue T>
template<typename Engine>
EngineResult<Parameter<T>> Parameter<T>::from_host(
    const Engine& engine, const Shape& shape, std::span<const T> data) {
    auto value = engine.template from_host<T>(shape, data);
    if (!value) {
        return std::unexpected(value.error());
    }

    return with_zero_grad(engine, std::move(*value));
}

template<TrainingValue T>
template<typename Engine, Initializer Policy>
EngineResult<Parameter<T>> Parameter<T>::initialize(
    const Engine& engine, const Shape& shape, Policy policy, std::mt19937_64& rng) {
    auto value = neuralforge::initialize<T>(engine, shape, policy, rng);
    if (!value) {
        return std::unexpected(value.error());
    }
    return with_zero_grad(engine, std::move(*value));
}

template<TrainingValue T>
template<typename Engine>
EngineResult<Parameter<T>> Parameter<T>::from_matrix(const Engine& engine, const Tensor<T>& value) {
    if (auto status = engine.check_matrix(value); !status) {
        return std::unexpected(status.error());
    }
    if (!value.layout().is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }
    try {
        return with_zero_grad(engine, value);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<typename Engine>
EngineResult<Parameter<T>> Parameter<T>::with_zero_grad(const Engine& engine, Tensor<T> value) {
    auto grad = engine.template zeros<T>(value.layout().shape());
    if (!grad) {
        return std::unexpected(grad.error());
    }

    return Parameter(std::move(value), std::move(*grad));
}

template<TrainingValue T>
const Tensor<T>& Parameter<T>::value() const & noexcept {
    return value_;
}

template<TrainingValue T>
const Tensor<T>& Parameter<T>::grad() const & noexcept {
    return grad_;
}

template<TrainingValue T>
template<typename Engine>
EngineResult<void> Parameter<T>::accumulate_grad(const Engine& engine, const Tensor<T>& delta) {
    return engine.add_inplace(grad_, delta);
}

template<TrainingValue T>
template<typename Engine>
EngineResult<void> Parameter<T>::zero_grad(const Engine& engine) {
    return engine.zero_inplace(grad_);
}

template<TrainingValue T>
template<typename Engine>
EngineResult<void> Parameter<T>::apply_update(
    const Engine& engine, const Tensor<T>& direction, accumulator_t<T> scale) {
    return engine.add_scaled_inplace(value_, direction, scale);
}

} // namespace neuralforge
