#pragma once

#include <cmath>
#include <expected>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/nn/parameter.h>

namespace neuralforge {

enum class OptimizerError {
    invalid_learning_rate
};

// 随机梯度下降 value -= learning_rate * grad
template<TrainingValue T>
class SGD {
public:
    using scalar_type = accumulator_t<T>;

    [[nodiscard]] static std::expected<SGD, OptimizerError> create(scalar_type learning_rate);

    template<detail::UpdatesParameter<T> Engine>
    [[nodiscard]] EngineResult<void> step(const Engine& engine, Parameter<T>& param) const;

private:
    explicit SGD(scalar_type learning_rate) noexcept;
    scalar_type learning_rate_;
};

template<TrainingValue T>
SGD<T>::SGD(scalar_type learning_rate) noexcept
    : learning_rate_(learning_rate) {}

template<TrainingValue T>
std::expected<SGD<T>, OptimizerError> SGD<T>::create(scalar_type learning_rate) {
    if (!std::isfinite(learning_rate) || learning_rate <= 0) {
        return std::unexpected(OptimizerError::invalid_learning_rate);
    }
    return SGD(learning_rate);
}

template<TrainingValue T>
template<detail::UpdatesParameter<T> Engine>
EngineResult<void> SGD<T>::step(const Engine& engine, Parameter<T>& param) const {
    return param.apply_update(engine, param.grad(), -learning_rate_);
}

} // namespace neuralforge
