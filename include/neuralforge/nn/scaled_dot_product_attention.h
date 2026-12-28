#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <initializer_list>
#include <new>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept AttentionProducts = requires(const E& engine, const Tensor<T>& x) {
    { engine.check_compute_input(x, 4) } -> std::same_as<EngineResult<void>>;
    { engine.permute_view(x, {0, 1, 3, 2}) } -> std::same_as<EngineResult<Tensor<T>>>;
    { engine.template batched_matmul_as<accumulator_t<T>>(x, x) } -> std::same_as<EngineResult<Tensor<accumulator_t<T>>>>;
};

template<typename E, typename T>
concept AttentionForward = AttentionProducts<E, T> && requires(
    const E& engine, const Tensor<T>& x, const Tensor<accumulator_t<T>>& p, accumulator_t<T> scale
) {
    { engine.causal_softmax(p, scale) } -> std::same_as<EngineResult<Tensor<accumulator_t<T>>>>;
    { engine.batched_weighted_sum(p, x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept AttentionBackward = AttentionProducts<E, T> && requires(
    const E& engine, const Tensor<T>& x, const Tensor<accumulator_t<T>>& p, accumulator_t<T> scale
) {
    { engine.permute_view(p, {0, 1, 3, 2}) } -> std::same_as<EngineResult<Tensor<accumulator_t<T>>>>;
    { engine.causal_softmax_backward(p, p, scale) } -> std::same_as<EngineResult<Tensor<accumulator_t<T>>>>;
    { engine.template batched_matmul_as<T>(p, x) } -> std::same_as<EngineResult<Tensor<T>>>;
};

} // namespace detail

// 因果自注意力。Q、K 为 [B,H,T,D]，V、输出为 [B,H,T,Dv]。各头独立，输入允许共享存储。
// T、D、Dv 须为正。B 或 H 为零时保留空形状。输入应为有限值。
template<TrainingValue T>
class ScaledDotProductAttention {
    // S、P、dP、dS 保留累加精度，避免在缩放或相减前舍入到 f16。
    using Acc = accumulator_t<T>;

public:
    using value_type = T;

    class TrainingPass {
    public:
        TrainingPass(TrainingPass&&) noexcept = default;
        TrainingPass& operator=(TrainingPass&&) noexcept = default;

        Tensor<T> output;

    private:
        friend class ScaledDotProductAttention;
        TrainingPass(Tensor<T> y, const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v, Tensor<Acc> probabilities);

        Tensor<T> q_, k_, v_;
        Tensor<Acc> probabilities_;
    };

    struct Gradients {
        Tensor<T> dq, dk, dv;
    };

    // P = causal_softmax(Q Kᵀ, 1 / sqrt(D))，返回独立连续的 P V，推理结束后不保留 P。
    template<detail::AttentionForward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v) const;

    // 保存本次前向的概率和输入视图。反向结束前，调用方须保持 Q、K、V 的底层数据不变。
    template<detail::AttentionForward<T> Engine>
    [[nodiscard]] EngineResult<TrainingPass> forward_train(const Engine& engine, const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v) const;

    // dy 与 V 同形。三个梯度各自独立，按输入的逻辑形状返回，不原地累加。
    template<detail::AttentionBackward<T> Engine>
    [[nodiscard]] EngineResult<Gradients> backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const;

private:
    [[nodiscard]] static accumulator_t<T> scale(const Tensor<T>& q) noexcept;

    template<typename Engine>
    [[nodiscard]] static EngineResult<Tensor<Acc>> probabilities(const Engine& engine, const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v);

    template<typename Engine>
    [[nodiscard]] static EngineResult<Tensor<Acc>> score_gradient(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy);
};

template<TrainingValue T>
ScaledDotProductAttention<T>::TrainingPass::TrainingPass(
    Tensor<T> y, const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v, Tensor<Acc> probabilities
) : output(std::move(y)), q_(q), k_(k), v_(v), probabilities_(std::move(probabilities)) {}

template<TrainingValue T>
accumulator_t<T> ScaledDotProductAttention<T>::scale(const Tensor<T>& q) noexcept {
    return accumulator_t<T>{1} / std::sqrt(static_cast<accumulator_t<T>>(q.layout().shape().dimensions().back()));
}

template<TrainingValue T>
template<typename Engine>
EngineResult<Tensor<accumulator_t<T>>> ScaledDotProductAttention<T>::probabilities(const Engine& engine, const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v) {
    // 在分配 T × T 得分前检查所有输入。V 的末轴允许与 Q、K 不同。
    for (const auto* x : {&q, &k, &v}) {
        if (auto status = engine.check_compute_input(*x, 4); !status) {
            return std::unexpected(status.error());
        }
    }
    const auto dims = q.layout().shape().dimensions();
    const auto values = v.layout().shape().dimensions();
    if (q.layout().shape() != k.layout().shape() || !std::ranges::equal(dims.first(3), values.first(3))) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (dims[2] == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    if (dims[3] == 0 || values[3] == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto kt = engine.permute_view(k, {0, 1, 3, 2});
    if (!kt) {
        return std::unexpected(kt.error());
    }
    auto scores = engine.template batched_matmul_as<Acc>(q, *kt);
    if (!scores) {
        return std::unexpected(scores.error());
    }
    return engine.causal_softmax(*scores, scale(q));
}

template<TrainingValue T>
template<detail::AttentionForward<T> Engine>
EngineResult<Tensor<T>> ScaledDotProductAttention<T>::forward(const Engine& engine, const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v) const {
    auto p = probabilities(engine, q, k, v);
    if (!p) {
        return std::unexpected(p.error());
    }
    return engine.batched_weighted_sum(*p, v);
}

template<TrainingValue T>
template<detail::AttentionForward<T> Engine>
auto ScaledDotProductAttention<T>::forward_train(const Engine& engine, const Tensor<T>& q, const Tensor<T>& k, const Tensor<T>& v) const -> EngineResult<TrainingPass> {
    auto p = probabilities(engine, q, k, v);
    if (!p) {
        return std::unexpected(p.error());
    }
    auto output = engine.batched_weighted_sum(*p, v);
    if (!output) {
        return std::unexpected(output.error());
    }
    try {
        return TrainingPass(std::move(*output), q, k, v, std::move(*p));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<typename Engine>
EngineResult<Tensor<accumulator_t<T>>> ScaledDotProductAttention<T>::score_gradient(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) {
    if (auto status = engine.check_compute_input(pass.v_, 4); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = engine.check_compute_input(dy, 4); !status) {
        return std::unexpected(status.error());
    }
    if (pass.v_.layout().shape() != dy.layout().shape()) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    auto vt = engine.permute_view(pass.v_, {0, 1, 3, 2});
    if (!vt) {
        return std::unexpected(vt.error());
    }
    auto dp = engine.template batched_matmul_as<Acc>(dy, *vt);
    if (!dp) {
        return std::unexpected(dp.error());
    }
    // dP = dY Vᵀ 仅用于计算 dS。因果 Softmax 的反向已包含 1 / sqrt(D)。
    return engine.causal_softmax_backward(pass.probabilities_, *dp, scale(pass.q_));
}

template<TrainingValue T>
template<detail::AttentionBackward<T> Engine>
auto ScaledDotProductAttention<T>::backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const -> EngineResult<Gradients> {
    const auto transpose_product = [&](const Tensor<Acc>& left, const Tensor<T>& right) -> EngineResult<Tensor<T>> {
        auto transposed = engine.permute_view(left, {0, 1, 3, 2});
        if (!transposed) {
            return std::unexpected(transposed.error());
        }
        return engine.template batched_matmul_as<T>(*transposed, right);
    };
    auto ds = score_gradient(engine, pass, dy);
    if (!ds) {
        return std::unexpected(ds.error());
    }
    auto dq = engine.template batched_matmul_as<T>(*ds, pass.k_);
    if (!dq) {
        return std::unexpected(dq.error());
    }
    auto dk = transpose_product(*ds, pass.q_);
    if (!dk) {
        return std::unexpected(dk.error());
    }
    auto dv = transpose_product(pass.probabilities_, dy);
    if (!dv) {
        return std::unexpected(dv.error());
    }
    return Gradients{std::move(*dq), std::move(*dk), std::move(*dv)};
}

} // namespace neuralforge
