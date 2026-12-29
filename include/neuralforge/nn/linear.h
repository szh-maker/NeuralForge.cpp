#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <expected>
#include <initializer_list>
#include <new>
#include <optional>
#include <random>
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
concept BindsParameters = requires(const E& engine, const Tensor<T>& x) {
    Parameter<T>::from_matrix(engine, x);
    { engine.check_disjoint(x, x) } -> std::same_as<EngineResult<void>>;
};

template<typename E, typename T>
concept FusedLinearForward = requires(const E& engine, const Tensor<T>& x) {
    { engine.matmul_bias(x, x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept FusedLinearReLU = requires(const E& engine, const Tensor<T>& x) {
    { engine.matmul_bias_positive(x, x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept LinearForward = FusedLinearForward<E, T> || requires(const E& engine, const Tensor<T>& x) {
    { engine.matmul(x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
    { engine.add_column_bias(x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept LinearRowsForward = requires(const E& engine, const Tensor<T>& x, Tensor<T>& y) {
    { engine.transpose_view(x) } -> std::same_as<EngineResult<Tensor<T>>>;
    { engine.matmul(x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
    { engine.broadcast_view(x, x.layout().shape()) } -> std::same_as<EngineResult<Tensor<T>>>;
    { engine.add_inplace(y, x) } -> std::same_as<EngineResult<void>>;
};

template<typename E, typename T>
concept LinearBackward = ChecksMatrix<E, T> && requires(const E& engine, const Tensor<T>& x) {
    { engine.transpose_view(x) } -> std::same_as<EngineResult<Tensor<T>>>;
    { engine.matmul(x, x) } -> std::same_as<EngineResult<Tensor<T>>>;
    { engine.sum_columns(x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

} // namespace detail

// 一次反向传播产生的梯度
template<TrainingValue T>
struct LinearGradients {
    LinearGradients(Tensor<T> dx, Tensor<T> dw, Tensor<T> db) noexcept;
    LinearGradients(const LinearGradients&) = default;
    LinearGradients(LinearGradients&&) noexcept = default;
    LinearGradients& operator=(LinearGradients other) noexcept;

    Tensor<T> dx;  // 与输入同形，按行投影时为 [tokens, in_features]。
    Tensor<T> dw;  // [out_features, in_features]
    Tensor<T> db;  // [out_features, 1]
};

// 全连接层
// Y = W × X + b
template<TrainingValue T>
class Linear {
public:
    using value_type = T;
    using Parameters = std::array<Parameter<T>, 2>;

    Linear(const Linear&) = default;
    Linear(Linear&&) noexcept = default;
    Linear& operator=(Linear other) noexcept;

    // 共享同一上下文的权重 [out_features, in_features] 和偏置 [out_features, 1]，特征数均须为正。
    template<detail::ChecksMatrix<T> Engine>
    [[nodiscard]] static EngineResult<Linear> create(const Engine& engine, const Tensor<T>& weight, const Tensor<T>& bias);

    // 输入、输出特征数均须为正。默认采用适合后接 ReLU 的 He 正态权重和零偏置。
    template<typename Engine, Initializer Weight = HeNormal, Initializer Bias = Zeros>
    requires detail::InitializesTensor<Engine, T, Weight> && detail::InitializesTensor<Engine, T, Bias>
    [[nodiscard]] static EngineResult<Linear> create(
        const Engine& engine, std::size_t in_features, std::size_t out_features,
        Weight weight_init = {}, Bias bias_init = {}, std::mt19937_64& rng = default_initializer_rng());

    template<typename Engine>
    requires detail::GeneratesTensor<Engine, T> && detail::CreatesZeros<Engine, T>
    [[nodiscard]] static EngineResult<Linear> create(const Engine& engine, std::size_t in_features, std::size_t out_features, std::mt19937_64& rng);

    // 训练前调用一次。权重和偏置须连续且互不重叠，返回的参数共享层的值，各自持有新的零梯度。
    template<detail::BindsParameters<T> Engine>
    [[nodiscard]] EngineResult<Parameters> make_parameters(const Engine& engine) const;

    // 供模型组装时检查设备和层间形状，引用的生命周期由当前层管理。
    [[nodiscard]] const Tensor<T>& weight() const & noexcept;
    [[nodiscard]] const Tensor<T>& bias() const & noexcept;
    const Tensor<T>& weight() const && = delete;
    const Tensor<T>& bias() const && = delete;

    // 每列一个样本，输入 [in_features, batch_size]，输出 [out_features, batch_size]。引擎支持时融合列偏置。
    template<detail::LinearForward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<T>& input) const;

    // X [tokens, in] × Wᵀ + bᵀ。返回连续的 [tokens, out]，权重和偏置格式保持不变。
    template<detail::LinearRowsForward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward_rows(const Engine& engine, const Tensor<T>& input) const;

    // 仅在引擎支持融合时提供。形状与 forward 相同，计算 ReLU(W × X + b)。
    template<detail::FusedLinearReLU<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward_relu(const Engine& engine, const Tensor<T>& input) const;

    // dy 与前向输出同形。前向到反向之间，调用方须保持输入和权重的值不变。
    template<detail::LinearBackward<T> Engine>
    [[nodiscard]] EngineResult<LinearGradients<T>> backward(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy) const;

    // dX = dY × W，dW = dYᵀ × X，db 沿 token 轴求和，返回 [out, 1]。
    template<detail::LinearBackward<T> Engine>
    [[nodiscard]] EngineResult<LinearGradients<T>> backward_rows(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy) const;

    // 与 backward 使用相同的输入和校验，按权重、偏置的顺序返回梯度，跳过 dX。
    template<detail::LinearBackward<T> Engine>
    [[nodiscard]] EngineResult<std::array<Tensor<T>, 2>> backward_parameters(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy) const;

private:
    Linear(Tensor<T> weight, Tensor<T> bias) noexcept;

    template<typename Engine>
    EngineResult<std::array<Tensor<T>, 2>> run_backward(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy, std::optional<Tensor<T>>* dx) const;

    Tensor<T> weight_;
    Tensor<T> bias_;
};

template<TrainingValue T>
LinearGradients<T>::LinearGradients(Tensor<T> dx, Tensor<T> dw, Tensor<T> db) noexcept
    : dx(std::move(dx)), dw(std::move(dw)), db(std::move(db)) {}

template<TrainingValue T>
LinearGradients<T>& LinearGradients<T>::operator=(LinearGradients other) noexcept {
    dx.swap(other.dx);
    dw.swap(other.dw);
    db.swap(other.db);
    return *this;
}

template<TrainingValue T>
Linear<T>::Linear(Tensor<T> weight, Tensor<T> bias) noexcept
    : weight_(std::move(weight)), bias_(std::move(bias)) {}

template<TrainingValue T>
Linear<T>& Linear<T>::operator=(Linear other) noexcept {
    weight_.swap(other.weight_);
    bias_.swap(other.bias_);
    return *this;
}

template<TrainingValue T>
template<detail::ChecksMatrix<T> Engine>
EngineResult<Linear<T>> Linear<T>::create(const Engine& engine, const Tensor<T>& weight, const Tensor<T>& bias) {
    for (const auto* tensor : {&weight, &bias}) {
        if (auto status = engine.check_matrix(*tensor); !status) {
            return std::unexpected(status.error());
        }
    }
    const auto w = weight.layout().shape().dimensions();
    const auto b = bias.layout().shape().dimensions();
    if (w[0] == 0 || w[1] == 0 || b[0] != w[0] || b[1] != 1) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }

    // Tensor 共享存储，复制各自的布局仍可能分配内存。
    try {
        return Linear(weight, bias);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<typename Engine, Initializer Weight, Initializer Bias>
requires detail::InitializesTensor<Engine, T, Weight> && detail::InitializesTensor<Engine, T, Bias>
EngineResult<Linear<T>> Linear<T>::create(
    const Engine& engine, std::size_t in_features, std::size_t out_features,
    Weight weight_init, Bias bias_init, std::mt19937_64& rng) {
    if (in_features == 0 || out_features == 0) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    const auto w = Shape::create({out_features, in_features});
    const auto b = Shape::create({out_features, 1});
    if (!w || !b) {
        const auto error = !w ? w.error() : b.error();
        return std::unexpected(EngineError{error == ShapeError::allocation_failure
            ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow});
    }
    auto weight = initialize<T>(engine, *w, weight_init, rng);
    if (!weight) {
        return std::unexpected(weight.error());
    }
    auto bias = initialize<T>(engine, *b, bias_init, rng);
    if (!bias) {
        return std::unexpected(bias.error());
    }
    return Linear(std::move(*weight), std::move(*bias));
}

template<TrainingValue T>
template<typename Engine>
requires detail::GeneratesTensor<Engine, T> && detail::CreatesZeros<Engine, T>
EngineResult<Linear<T>> Linear<T>::create(const Engine& engine, std::size_t in_features, std::size_t out_features, std::mt19937_64& rng) {
    return create(engine, in_features, out_features, HeNormal{}, Zeros{}, rng);
}

template<TrainingValue T>
const Tensor<T>& Linear<T>::weight() const & noexcept {
    return weight_;
}

template<TrainingValue T>
const Tensor<T>& Linear<T>::bias() const & noexcept {
    return bias_;
}

template<TrainingValue T>
template<detail::BindsParameters<T> Engine>
auto Linear<T>::make_parameters(const Engine& engine) const -> EngineResult<Parameters> {
    if (auto status = engine.check_disjoint(weight_, bias_); !status) {
        return std::unexpected(status.error());
    }
    auto weight = Parameter<T>::from_matrix(engine, weight_);
    if (!weight) {
        return std::unexpected(weight.error());
    }
    auto bias = Parameter<T>::from_matrix(engine, bias_);
    if (!bias) {
        return std::unexpected(bias.error());
    }
    return Parameters{std::move(*weight), std::move(*bias)};
}

template<TrainingValue T>
template<detail::LinearForward<T> Engine>
EngineResult<Tensor<T>> Linear<T>::forward(const Engine& engine, const Tensor<T>& input) const {
    if constexpr (detail::FusedLinearForward<Engine, T>) {
        return engine.matmul_bias(weight_, input, bias_);
    } else {
        auto z = engine.matmul(weight_, input);
        if (!z) {
            return z;
        }
        return engine.add_column_bias(*z, bias_);
    }
}

template<TrainingValue T>
template<detail::LinearRowsForward<T> Engine>
EngineResult<Tensor<T>> Linear<T>::forward_rows(const Engine& engine, const Tensor<T>& input) const {
    auto wt = engine.transpose_view(weight_);
    if (!wt) {
        return std::unexpected(wt.error());
    }
    auto y = engine.matmul(input, *wt);
    if (!y) {
        return y;
    }
    auto row = engine.transpose_view(bias_);
    if (!row) {
        return std::unexpected(row.error());
    }
    auto bias = engine.broadcast_view(*row, y->layout().shape());
    if (!bias) {
        return std::unexpected(bias.error());
    }
    if (auto status = engine.add_inplace(*y, *bias); !status) {
        return std::unexpected(status.error());
    }
    return y;
}

template<TrainingValue T>
template<detail::FusedLinearReLU<T> Engine>
EngineResult<Tensor<T>> Linear<T>::forward_relu(const Engine& engine, const Tensor<T>& input) const {
    return engine.matmul_bias_positive(weight_, input, bias_);
}

template<TrainingValue T>
template<detail::LinearBackward<T> Engine>
EngineResult<LinearGradients<T>> Linear<T>::backward(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy) const {
    std::optional<Tensor<T>> dx;
    auto gradients = run_backward(engine, input, dy, &dx);
    if (!gradients) {
        return std::unexpected(gradients.error());
    }
    auto& [dw, db] = *gradients;
    return LinearGradients<T>{std::move(*dx), std::move(dw), std::move(db)};
}

template<TrainingValue T>
template<detail::LinearBackward<T> Engine>
EngineResult<LinearGradients<T>> Linear<T>::backward_rows(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy) const {
    // 参数梯度沿用列样本实现。直接计算 dY × W，令 dX 的每行特征连续。
    auto xt = engine.transpose_view(input);
    if (!xt) {
        return std::unexpected(xt.error());
    }
    auto dyt = engine.transpose_view(dy);
    if (!dyt) {
        return std::unexpected(dyt.error());
    }
    auto params = backward_parameters(engine, *xt, *dyt);
    if (!params) {
        return std::unexpected(params.error());
    }
    auto dx = engine.matmul(dy, weight_);
    if (!dx) {
        return std::unexpected(dx.error());
    }
    return LinearGradients<T>{std::move(*dx), std::move((*params)[0]), std::move((*params)[1])};
}

template<TrainingValue T>
template<detail::LinearBackward<T> Engine>
EngineResult<std::array<Tensor<T>, 2>> Linear<T>::backward_parameters(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy) const {
    return run_backward(engine, input, dy, nullptr);
}

template<TrainingValue T>
template<typename Engine>
EngineResult<std::array<Tensor<T>, 2>> Linear<T>::run_backward(const Engine& engine, const Tensor<T>& input, const Tensor<T>& dy, std::optional<Tensor<T>>* dx) const {
    // 先验证所有维度，避免为错误的 batch 分配梯度。
    for (const auto* tensor : {&weight_, &input, &dy}) {
        if (auto status = engine.check_matrix(*tensor); !status) {
            return std::unexpected(status.error());
        }
    }
    const auto w = weight_.layout().shape().dimensions();
    const auto x = input.layout().shape().dimensions();
    const auto g = dy.layout().shape().dimensions();
    if (x[0] != w[1] || g[0] != w[0] || g[1] != x[1]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }

    if (dx) {
        // dX = W^T × dY
        auto wt = engine.transpose_view(weight_);
        if (!wt) {
            return std::unexpected(wt.error());
        }
        auto gradient = engine.matmul(*wt, dy);
        if (!gradient) {
            return std::unexpected(gradient.error());
        }
        dx->emplace(std::move(*gradient));
    }

    auto xt = engine.transpose_view(input);
    if (!xt) {
        return std::unexpected(xt.error());
    }

    // dW = dY × X^T
    auto dw = engine.matmul(dy, *xt);
    if (!dw) {
        return std::unexpected(dw.error());
    }

    // db = sum(dY, axis=1)
    auto db = engine.sum_columns(dy);
    if (!db) {
        return std::unexpected(db.error());
    }

    return std::array{std::move(*dw), std::move(*db)};
}

} // namespace neuralforge
