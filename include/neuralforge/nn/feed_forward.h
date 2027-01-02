#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <type_traits>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/detail/sequence.h>
#include <neuralforge/nn/gelu.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/parameter.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept FeedForwardInference = SequenceViews<E, T> && LinearRowsForward<E, T> && GeluForward<E, T>;

template<typename E, typename T>
concept FeedForwardBackward = SequenceViews<E, T> && LinearBackward<E, T> && GeluBackward<E, T>;

} // namespace detail

// 逐 token 计算 Linear(C,H) → GELU → Linear(H,C)。输入输出均为连续的 [B,T,C]。
// 允许空批次和空序列。残差和归一化由调用方组合。
template<TrainingValue T>
class FeedForward {
    struct Projections {
        Linear<T> up, down;
    };

public:
    using value_type = T;
    using Parameters = std::array<Parameter<T>, 4>;

    struct Gradients {
        Tensor<T> dx;
        std::array<Tensor<T>, 4> dparams;
    };

    class TrainingPass {
    public:
        TrainingPass(TrainingPass&&) noexcept = default;
        TrainingPass& operator=(TrainingPass&&) noexcept = default;

        Tensor<T> output;

    private:
        friend class FeedForward;
        TrainingPass(
            Tensor<T> y, std::shared_ptr<const Projections> owner,
            Tensor<T> tokens, Tensor<T> preactivation, Tensor<T> hidden
        ) noexcept;

        std::shared_ptr<const Projections> owner_;
        std::size_t batch_, length_;
        Tensor<T> tokens_, preactivation_, hidden_;
    };

    // 默认隐藏宽度 H = 4C。两个投影使用 Xavier 均匀权重和零偏置。
    template<detail::FeedForwardInference<T> Engine>
    requires detail::GeneratesTensor<Engine, T> && detail::CreatesZeros<Engine, T>
    [[nodiscard]] static EngineResult<FeedForward> create(const Engine& engine, std::size_t embed_dim, std::mt19937_64& rng = default_initializer_rng());

    template<detail::FeedForwardInference<T> Engine>
    requires detail::GeneratesTensor<Engine, T> && detail::CreatesZeros<Engine, T>
    [[nodiscard]] static EngineResult<FeedForward> create(const Engine& engine, std::size_t embed_dim, std::size_t hidden_dim, std::mt19937_64& rng = default_initializer_rng());

    // 共享已有投影的权重和偏置，权重形状分别为 [H,C] 和 [C,H]。
    template<detail::FeedForwardInference<T> Engine>
    requires detail::ChecksMatrix<Engine, T>
    [[nodiscard]] static EngineResult<FeedForward> create(const Engine& engine, const Linear<T>& up, const Linear<T>& down);

    [[nodiscard]] std::size_t embed_dim() const noexcept;
    [[nodiscard]] std::size_t hidden_dim() const noexcept;

    // 参数和梯度顺序为 up.weight、up.bias、down.weight、down.bias。参数需连续且互不重叠。
    template<detail::BindsParameters<T> Engine>
    [[nodiscard]] EngineResult<Parameters> make_parameters(const Engine& engine) const;

    // 与 make_parameters 顺序一致的共享值张量，不分配梯度。
    template<detail::ChecksMatrix<T> Engine>
    [[nodiscard]] EngineResult<std::array<Tensor<T>, 4>> parameter_values(const Engine& engine) const;

    template<detail::FeedForwardInference<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<T>& input) const;

    // 训练记录共享输入存储。所有反向完成前保持输入和参数不变。
    template<detail::FeedForwardInference<T> Engine>
    [[nodiscard]] EngineResult<TrainingPass> forward_train(const Engine& engine, const Tensor<T>& input) const;

    // 接受本层及其副本的训练记录。移走 output 后仍可反向，dy 必须与原输出同形。
    template<detail::FeedForwardBackward<T> Engine>
    [[nodiscard]] EngineResult<Gradients> backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const;

private:
    explicit FeedForward(std::shared_ptr<const Projections> projections) noexcept;

    template<bool Training, typename Engine>
    [[nodiscard]] EngineResult<std::conditional_t<Training, TrainingPass, Tensor<T>>> run_forward(const Engine& engine, const Tensor<T>& input) const;

    std::shared_ptr<const Projections> projections_;
};

template<TrainingValue T>
FeedForward<T>::TrainingPass::TrainingPass(
    Tensor<T> y, std::shared_ptr<const Projections> owner,
    Tensor<T> tokens, Tensor<T> preactivation, Tensor<T> hidden
) noexcept : output(std::move(y)), owner_(std::move(owner)),
             batch_(output.layout().shape().dimensions()[0]), length_(output.layout().shape().dimensions()[1]),
             tokens_(std::move(tokens)), preactivation_(std::move(preactivation)), hidden_(std::move(hidden)) {}

template<TrainingValue T>
FeedForward<T>::FeedForward(std::shared_ptr<const Projections> projections) noexcept : projections_(std::move(projections)) {}

template<TrainingValue T>
template<detail::FeedForwardInference<T> Engine>
requires detail::GeneratesTensor<Engine, T> && detail::CreatesZeros<Engine, T>
auto FeedForward<T>::create(const Engine& engine, std::size_t embed_dim, std::mt19937_64& rng) -> EngineResult<FeedForward> {
    if (embed_dim > std::numeric_limits<std::size_t>::max() / 4) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    return create(engine, embed_dim, 4 * embed_dim, rng);
}

template<TrainingValue T>
template<detail::FeedForwardInference<T> Engine>
requires detail::GeneratesTensor<Engine, T> && detail::CreatesZeros<Engine, T>
auto FeedForward<T>::create(const Engine& engine, std::size_t embed_dim, std::size_t hidden_dim, std::mt19937_64& rng) -> EngineResult<FeedForward> {
    if (embed_dim == 0 || hidden_dim == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto up = Linear<T>::create(engine, embed_dim, hidden_dim, XavierUniform{}, Zeros{}, rng);
    if (!up) {
        return std::unexpected(up.error());
    }
    auto down = Linear<T>::create(engine, hidden_dim, embed_dim, XavierUniform{}, Zeros{}, rng);
    if (!down) {
        return std::unexpected(down.error());
    }
    try {
        return FeedForward(std::make_shared<Projections>(std::move(*up), std::move(*down)));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<detail::FeedForwardInference<T> Engine>
requires detail::ChecksMatrix<Engine, T>
auto FeedForward<T>::create(const Engine& engine, const Linear<T>& up, const Linear<T>& down) -> EngineResult<FeedForward> {
    for (const auto* p : {&up.weight(), &up.bias(), &down.weight(), &down.bias()}) {
        if (auto status = engine.check_matrix(*p); !status) {
            return std::unexpected(status.error());
        }
    }
    const auto in = up.weight().layout().shape().dimensions();
    const auto out = down.weight().layout().shape().dimensions();
    if (in[0] != out[1] || in[1] != out[0]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    try {
        return FeedForward(std::make_shared<Projections>(up, down));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
std::size_t FeedForward<T>::embed_dim() const noexcept {
    return projections_ ? projections_->up.weight().layout().shape().dimensions()[1] : 0;
}

template<TrainingValue T>
std::size_t FeedForward<T>::hidden_dim() const noexcept {
    return projections_ ? projections_->up.weight().layout().shape().dimensions()[0] : 0;
}

template<TrainingValue T>
template<detail::BindsParameters<T> Engine>
auto FeedForward<T>::make_parameters(const Engine& engine) const -> EngineResult<Parameters> {
    if (!projections_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return detail::projection_parameters(engine, projections_->up, projections_->down);
}

template<TrainingValue T>
template<detail::ChecksMatrix<T> Engine>
EngineResult<std::array<Tensor<T>, 4>> FeedForward<T>::parameter_values(const Engine& engine) const {
    if (!projections_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    const auto& up = projections_->up;
    const auto& down = projections_->down;
    return detail::parameter_values(engine, up.weight(), up.bias(), down.weight(), down.bias());
}

template<TrainingValue T>
template<detail::FeedForwardInference<T> Engine>
EngineResult<Tensor<T>> FeedForward<T>::forward(const Engine& engine, const Tensor<T>& input) const {
    return run_forward<false>(engine, input);
}

template<TrainingValue T>
template<detail::FeedForwardInference<T> Engine>
auto FeedForward<T>::forward_train(const Engine& engine, const Tensor<T>& input) const -> EngineResult<TrainingPass> {
    return run_forward<true>(engine, input);
}

template<TrainingValue T>
template<bool Training, typename Engine>
auto FeedForward<T>::run_forward(const Engine& engine, const Tensor<T>& input) const -> EngineResult<std::conditional_t<Training, TrainingPass, Tensor<T>>> {
    auto tokens = detail::token_rows(engine, input, embed_dim(), false);
    if (!tokens) {
        return std::unexpected(tokens.error());
    }
    auto z = projections_->up.forward_rows(engine, *tokens);
    if (!z) {
        return std::unexpected(z.error());
    }
    auto hidden = [&] {
        if constexpr (Training) {
            return GELU<T>{}.forward(engine, *z);
        } else {
            // 推理只在激活期间使用 z，在分配输出投影前释放它。
            auto preactivation = std::move(*z);
            return GELU<T>{}.forward(engine, preactivation);
        }
    }();
    if (!hidden) {
        return std::unexpected(hidden.error());
    }
    auto projected = projections_->down.forward_rows(engine, *hidden);
    if (!projected) {
        return std::unexpected(projected.error());
    }
    auto output = engine.reshape_view(*projected, input.layout().shape());
    if (!output) {
        return std::unexpected(output.error());
    }
    if constexpr (Training) {
        return TrainingPass(std::move(*output), projections_, std::move(*tokens), std::move(*z), std::move(*hidden));
    } else {
        return output;
    }
}

template<TrainingValue T>
template<detail::FeedForwardBackward<T> Engine>
auto FeedForward<T>::backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const -> EngineResult<Gradients> {
    if (!projections_ || pass.owner_ != projections_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto rows = detail::token_rows(engine, dy, embed_dim(), false);
    if (!rows) {
        return std::unexpected(rows.error());
    }
    // B 和 T 必须分别匹配，不能只比较展平后的 token 数。
    const auto dims = dy.layout().shape().dimensions();
    if (dims[0] != pass.batch_ || dims[1] != pass.length_) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    auto down = projections_->down.backward_rows(engine, pass.hidden_, *rows);
    if (!down) {
        return std::unexpected(down.error());
    }
    auto dz = [&] {
        auto dh = std::move(down->dx);
        return GELU<T>{}.backward(engine, pass.preactivation_, dh);
    }();
    if (!dz) {
        return std::unexpected(dz.error());
    }
    auto up = projections_->up.backward_rows(engine, pass.tokens_, *dz);
    if (!up) {
        return std::unexpected(up.error());
    }
    auto dx = engine.reshape_view(up->dx, dy.layout().shape());
    if (!dx) {
        return std::unexpected(dx.error());
    }
    return Gradients{std::move(*dx), {std::move(up->dw), std::move(up->db), std::move(down->dw), std::move(down->db)}};
}

} // namespace neuralforge
