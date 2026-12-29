#pragma once

#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <memory>
#include <new>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/parameter.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept LayerNormParameters = requires(const E& engine, const Tensor<T>& x) {
    { engine.check_layer_norm_parameters(x, x) } -> std::same_as<EngineResult<void>>;
};

template<typename E, typename T>
concept LayerNormForward = requires(const E& engine, const Tensor<T>& x, accumulator_t<T> epsilon) {
    { engine.layer_norm(x, x, x, epsilon) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept LayerNormTrain = requires(const E& engine, const Tensor<T>& x, accumulator_t<T> epsilon) {
    { engine.layer_norm_train(x, x, x, epsilon) } -> std::same_as<EngineResult<LayerNormTraining<T>>>;
};

template<typename E, typename T>
concept LayerNormBackward = requires(const E& engine, const Tensor<accumulator_t<T>>& cache, const Tensor<T>& x) {
    { engine.layer_norm_backward(cache, x, x) } -> std::same_as<EngineResult<LayerNormGradients<T>>>;
};

} // namespace detail

// 对连续输入 [..., C] 的每一行独立归一化，使用总体方差和正的有限 epsilon。
// 输出与输入同形。所有前导维共享一组可训练的 [1, C] 缩放和平移参数。
template<TrainingValue T>
class LayerNorm {
    using Acc = accumulator_t<T>;

    struct Affine {
        Tensor<T> gamma, beta;
        Acc epsilon;
    };

public:
    using value_type = T;
    using Parameters = std::array<Parameter<T>, 2>;
    using Gradients = LayerNormGradients<T>;

    class TrainingPass {
    public:
        TrainingPass(TrainingPass&&) noexcept = default;
        TrainingPass& operator=(TrainingPass&&) noexcept = default;

        Tensor<T> output;

    private:
        friend class LayerNorm;
        TrainingPass(LayerNormTraining<T> result, std::shared_ptr<const Affine> owner) noexcept;

        Tensor<Acc> cache_;
        std::shared_ptr<const Affine> owner_;
    };

    // 初始化 gamma = 1、beta = 0，不消耗随机数。
    template<detail::LayerNormParameters<T> Engine>
    requires detail::GeneratesTensor<Engine, T> && detail::CreatesZeros<Engine, T>
    [[nodiscard]] static EngineResult<LayerNorm> create(const Engine& engine, std::size_t features, Acc epsilon = static_cast<Acc>(1e-5));

    // 共享已有参数。两个参数须连续、同形、互不重叠，Metal 要求独立分配。
    template<detail::LayerNormParameters<T> Engine>
    [[nodiscard]] static EngineResult<LayerNorm> create(const Engine& engine, const Tensor<T>& gamma, const Tensor<T>& beta, Acc epsilon = static_cast<Acc>(1e-5));

    [[nodiscard]] std::size_t features() const noexcept;
    [[nodiscard]] Acc epsilon() const noexcept;

    // 引用借用当前层持有的参数，不能在移走层后访问。
    [[nodiscard]] const Tensor<T>& gamma() const & noexcept;
    [[nodiscard]] const Tensor<T>& beta() const & noexcept;
    const Tensor<T>& gamma() const && = delete;
    const Tensor<T>& beta() const && = delete;

    // 返回 gamma、beta，两组参数与本层共享值，分别持有独立的零梯度。
    template<typename Engine>
    requires detail::CreatesZeros<Engine, T> && detail::ChecksMatrix<Engine, T>
    [[nodiscard]] EngineResult<Parameters> make_parameters(const Engine& engine) const;

    template<detail::LayerNormForward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<T>& input) const;

    // 训练记录持有独立缓存，移出 output 后仍可反向。所有反向结束前保持参数不变。
    template<detail::LayerNormTrain<T> Engine>
    [[nodiscard]] EngineResult<TrainingPass> forward_train(const Engine& engine, const Tensor<T>& input) const;

    template<detail::LayerNormBackward<T> Engine>
    [[nodiscard]] EngineResult<Gradients> backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const;

private:
    explicit LayerNorm(std::shared_ptr<const Affine> affine) noexcept;

    std::shared_ptr<const Affine> affine_;
};

template<TrainingValue T>
LayerNorm<T>::TrainingPass::TrainingPass(LayerNormTraining<T> result, std::shared_ptr<const Affine> owner) noexcept
    : output(std::move(result.output)), cache_(std::move(result.cache)), owner_(std::move(owner)) {}

template<TrainingValue T>
LayerNorm<T>::LayerNorm(std::shared_ptr<const Affine> affine) noexcept : affine_(std::move(affine)) {}

template<TrainingValue T>
template<detail::LayerNormParameters<T> Engine>
requires detail::GeneratesTensor<Engine, T> && detail::CreatesZeros<Engine, T>
auto LayerNorm<T>::create(const Engine& engine, std::size_t features, Acc epsilon) -> EngineResult<LayerNorm> {
    if (features == 0 || !std::isfinite(epsilon) || epsilon <= 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    const auto shape = Shape::create({1, features});
    if (!shape) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
    auto scale = initialize<T>(engine, *shape, Ones{});
    if (!scale) {
        return std::unexpected(scale.error());
    }
    auto shift = initialize<T>(engine, *shape, Zeros{});
    if (!shift) {
        return std::unexpected(shift.error());
    }
    try {
        return LayerNorm(std::make_shared<Affine>(std::move(*scale), std::move(*shift), epsilon));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<detail::LayerNormParameters<T> Engine>
auto LayerNorm<T>::create(const Engine& engine, const Tensor<T>& gamma, const Tensor<T>& beta, Acc epsilon) -> EngineResult<LayerNorm> {
    if (!std::isfinite(epsilon) || epsilon <= 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (auto status = engine.check_layer_norm_parameters(gamma, beta); !status) {
        return std::unexpected(status.error());
    }
    try {
        return LayerNorm(std::make_shared<Affine>(gamma, beta, epsilon));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
std::size_t LayerNorm<T>::features() const noexcept {
    return affine_ ? gamma().layout().shape().dimensions()[1] : 0;
}

template<TrainingValue T>
auto LayerNorm<T>::epsilon() const noexcept -> Acc {
    return affine_ ? affine_->epsilon : Acc{};
}

template<TrainingValue T>
const Tensor<T>& LayerNorm<T>::gamma() const & noexcept {
    assert(affine_);
    return affine_->gamma;
}

template<TrainingValue T>
const Tensor<T>& LayerNorm<T>::beta() const & noexcept {
    assert(affine_);
    return affine_->beta;
}

template<TrainingValue T>
template<typename Engine>
requires detail::CreatesZeros<Engine, T> && detail::ChecksMatrix<Engine, T>
auto LayerNorm<T>::make_parameters(const Engine& engine) const -> EngineResult<Parameters> {
    if (!affine_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto scale = Parameter<T>::from_matrix(engine, gamma());
    if (!scale) {
        return std::unexpected(scale.error());
    }
    auto shift = Parameter<T>::from_matrix(engine, beta());
    if (!shift) {
        return std::unexpected(shift.error());
    }
    return Parameters{std::move(*scale), std::move(*shift)};
}

template<TrainingValue T>
template<detail::LayerNormForward<T> Engine>
EngineResult<Tensor<T>> LayerNorm<T>::forward(const Engine& engine, const Tensor<T>& input) const {
    if (!affine_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return engine.layer_norm(input, gamma(), beta(), epsilon());
}

template<TrainingValue T>
template<detail::LayerNormTrain<T> Engine>
auto LayerNorm<T>::forward_train(const Engine& engine, const Tensor<T>& input) const -> EngineResult<TrainingPass> {
    if (!affine_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto result = engine.layer_norm_train(input, gamma(), beta(), epsilon());
    if (!result) {
        return std::unexpected(result.error());
    }
    return TrainingPass(std::move(*result), affine_);
}

template<TrainingValue T>
template<detail::LayerNormBackward<T> Engine>
auto LayerNorm<T>::backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const -> EngineResult<Gradients> {
    if (!affine_ || affine_ != pass.owner_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return engine.layer_norm_backward(pass.cache_, gamma(), dy);
}

} // namespace neuralforge
