#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/detail/adamw.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/parameter.h>

namespace neuralforge {

struct AdamWConfig {
    double learning_rate = 1e-3;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weight_decay = 0.01;
    bool fuse_parameters = false;  // 请求引擎融合整组更新，不支持时沿用逐项更新。
};

// 独立的宿主快照，按绑定顺序先存全部一阶矩，再存全部二阶矩。参数值和累计梯度由调用方管理。
template<TrainingValue T>
struct AdamWState {
    AdamWConfig config{};
    std::size_t step{};
    std::vector<std::size_t> no_decay{};
    std::vector<accumulator_t<T>> moments{};
};

namespace detail {

template<typename E, typename T>
concept ReadsAdamWState = requires(const E& engine, const Tensor<T>& value, const Tensor<accumulator_t<T>>& moment,
                                   std::span<accumulator_t<T>> dst) {
    { engine.check_compute_input(value, value.layout().shape().rank()) } -> std::same_as<EngineResult<void>>;
    { engine.read(moment, dst) } -> std::same_as<EngineResult<void>>;
};

template<typename E, typename T>
concept AdamWStep = requires(const E& engine, Tensor<T>& value, const Tensor<T>& gradient,
                             AdamWMoments<T>& moments, const AdamWUpdate<accumulator_t<T>>& update) {
    { engine.check_disjoint(value, gradient) } -> std::same_as<EngineResult<void>>;
    { engine.adamw_inplace(value, gradient, moments, update) } -> std::same_as<EngineResult<void>>;
};

template<typename E, typename T>
concept CreatesAdamW = AdamWStep<E, T> && CreatesZeros<E, accumulator_t<T>> &&
    requires(const E& engine, const Tensor<T>& value) {
        { engine.check_compute_input(value, value.layout().shape().rank()) } -> std::same_as<EngineResult<void>>;
    };

template<typename E, typename T>
concept RestoresAdamW = CreatesAdamW<E, T> && requires(const E& engine, std::span<Tensor<accumulator_t<T>>> dst,
                                                       std::span<const accumulator_t<T>> src) {
    { engine.write_many(dst, src) } -> std::same_as<EngineResult<void>>;
};

template<TrainingValue T>
[[nodiscard]] bool valid_adamw_moments(const AdamWState<T>& state) noexcept {
    const auto count = state.moments.size() / 2;
    for (std::size_t i = 0; i < count; ++i) {
        const auto first = state.moments[i];
        const auto second = state.moments[count + i];
        if (!std::isfinite(first) || !std::isfinite(second) || second < 0 ||
            (state.step == 0 && (first != 0 || second != 0))) {
            return false;
        }
    }
    return true;
}

template<typename E, typename T>
concept SupportsAdamWPlan = requires(
    const E& engine, AdamWPlan<T>& plan, std::span<const AdamWBinding<T>> bindings,
    std::span<const Tensor<T>> gradients, const AdamWUpdate<accumulator_t<T>>& update
) {
    { engine.prepare_adamw(bindings, true) } -> std::same_as<EngineResult<AdamWPlan<T>>>;
    { engine.adamw_multi_inplace(plan, gradients, update) } -> std::same_as<EngineResult<void>>;
};

template<std::floating_point Acc>
[[nodiscard]] EngineResult<AdamWUpdate<Acc>> adamw_coefficients(const AdamWConfig& config) noexcept {
    // 在转换到累加类型前检查范围，转换后还要排除 beta 舍入到 1 以及正数下溢到 0。
    const auto representable = [](double x) {
        return std::isfinite(x) && x >= 0 && x <= std::numeric_limits<Acc>::max() &&
               (x == 0 || static_cast<Acc>(x) > 0);
    };
    if (!representable(config.learning_rate) || config.learning_rate == 0 ||
        !representable(config.epsilon) || config.epsilon == 0 || !representable(config.weight_decay) ||
        !representable(config.beta1) || static_cast<Acc>(config.beta1) >= 1 ||
        !representable(config.beta2) || static_cast<Acc>(config.beta2) >= 1) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    const auto rate = static_cast<Acc>(config.learning_rate);
    const auto factor = 1 - rate * static_cast<Acc>(config.weight_decay);
    if (!std::isfinite(factor)) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return AdamWUpdate<Acc>{static_cast<Acc>(config.beta1), static_cast<Acc>(config.beta2), 1, 1,
                            rate, static_cast<Acc>(config.epsilon), factor};
}

} // namespace detail

// 按绑定顺序更新整组参数，每组只推进一次时间步。优化器独占矩，参数和可选的累计梯度与调用方共享存储。
template<TrainingValue T>
class AdamW {
public:
    using scalar_type = accumulator_t<T>;

    AdamW(AdamW&&) noexcept = default;
    AdamW& operator=(AdamW&&) noexcept = default;

    // 参数必须非空、连续且互不重叠。no_decay 列出只做自适应更新、不衰减的参数下标。
    template<detail::CreatesAdamW<T> Engine>
    [[nodiscard]] static EngineResult<AdamW> create(const Engine& engine, std::span<const Parameter<T>> params, AdamWConfig config = {}, std::span<const std::size_t> no_decay = {});

    // 只绑定权重，不分配累计梯度。每次更新必须使用 step(engine, gradients)。
    template<detail::CreatesAdamW<T> Engine>
    [[nodiscard]] static EngineResult<AdamW> create_direct(const Engine& engine, std::span<const Tensor<T>> values, AdamWConfig config = {}, std::span<const std::size_t> no_decay = {});

    // 按原绑定顺序提供已恢复的参数。免衰减索引须严格递增，矩使用累加类型。
    template<detail::RestoresAdamW<T> Engine>
    [[nodiscard]] static EngineResult<AdamW> from_state(const Engine& engine, std::span<const Parameter<T>> params, const AdamWState<T>& state);

    template<detail::RestoresAdamW<T> Engine>
    [[nodiscard]] static EngineResult<AdamW> from_state_direct(const Engine& engine, std::span<const Tensor<T>> values, const AdamWState<T>& state);

    // values 必须按绑定顺序指向原参数，避免将矩导出给同形的其他模型。
    template<detail::ReadsAdamWState<T> Engine>
    [[nodiscard]] EngineResult<AdamWState<T>> state(const Engine& engine, std::span<const Tensor<T>> values) const;

    [[nodiscard]] const AdamWConfig& config() const & noexcept;
    const AdamWConfig& config() const && = delete;

    [[nodiscard]] std::size_t step_count() const noexcept;

    // 省略梯度时须已绑定 Parameter。校验失败不修改任何参数、矩或步数。已发出的设备命令无法回滚。
    template<detail::AdamWStep<T> Engine>
    [[nodiscard]] EngineResult<void> step(const Engine& engine);

    template<detail::AdamWStep<T> Engine>
    [[nodiscard]] EngineResult<void> step(const Engine& engine, std::span<const Tensor<T>> gradients);

private:
    AdamW(AdamWPlan<T> plan, AdamWUpdate<scalar_type> coefficients, AdamWConfig config) noexcept;

    template<typename Engine, typename P>
    [[nodiscard]] static EngineResult<AdamW> bind(const Engine& engine, std::span<const P> params, AdamWConfig config, std::span<const std::size_t> no_decay);

    template<typename Engine, typename P>
    [[nodiscard]] static EngineResult<AdamW> restore(const Engine& engine, std::span<const P> params, const AdamWState<T>& state);

    template<typename Engine>
    [[nodiscard]] EngineResult<void> update(const Engine& engine, std::span<const Tensor<T>> gradients);

    AdamWPlan<T> plan_;
    AdamWUpdate<scalar_type> coefficients_;
    AdamWConfig config_;
    std::size_t steps_ = 0;
};

template<TrainingValue T>
AdamW<T>::AdamW(AdamWPlan<T> plan, AdamWUpdate<scalar_type> coefficients, AdamWConfig config) noexcept
    : plan_(std::move(plan)), coefficients_(coefficients), config_(config) {}

template<TrainingValue T>
template<detail::CreatesAdamW<T> Engine>
auto AdamW<T>::create(const Engine& engine, std::span<const Parameter<T>> params, AdamWConfig config, std::span<const std::size_t> no_decay) -> EngineResult<AdamW> {
    return bind(engine, params, config, no_decay);
}

template<TrainingValue T>
template<detail::CreatesAdamW<T> Engine>
auto AdamW<T>::create_direct(const Engine& engine, std::span<const Tensor<T>> values, AdamWConfig config, std::span<const std::size_t> no_decay) -> EngineResult<AdamW> {
    return bind(engine, values, config, no_decay);
}

template<TrainingValue T>
template<typename Engine, typename P>
auto AdamW<T>::bind(const Engine& engine, std::span<const P> params, AdamWConfig config, std::span<const std::size_t> no_decay) -> EngineResult<AdamW> {
    auto coefficients = detail::adamw_coefficients<scalar_type>(config);
    if (!coefficients || params.empty()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    for (auto index : no_decay) {
        if (index >= params.size()) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
    }
    std::vector<AdamWBinding<T>> bindings;
    if (params.size() > bindings.max_size()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    try {
        bindings.reserve(params.size());
        for (const auto& param : params) {
            if constexpr (std::same_as<P, Tensor<T>>) {
                bindings.push_back({param});
            } else {
                bindings.push_back({param.value(), param.grad()});
            }
        }
        for (auto index : no_decay) {
            bindings[index].decay = false;
        }
        const auto prepare = [&] {
            if constexpr (detail::SupportsAdamWPlan<Engine, T>) {
                return engine.prepare_adamw(std::span<const AdamWBinding<T>>{bindings}, config.fuse_parameters);
            } else {
                return detail::AdamWOperations::prepare<T>(engine, bindings);
            }
        };
        auto plan = prepare();
        if (!plan) {
            return std::unexpected(plan.error());
        }
        return AdamW(std::move(*plan), *coefficients, config);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<detail::RestoresAdamW<T> Engine>
auto AdamW<T>::from_state(const Engine& engine, std::span<const Parameter<T>> params, const AdamWState<T>& state) -> EngineResult<AdamW> {
    return restore(engine, params, state);
}

template<TrainingValue T>
template<detail::RestoresAdamW<T> Engine>
auto AdamW<T>::from_state_direct(const Engine& engine, std::span<const Tensor<T>> values, const AdamWState<T>& state) -> EngineResult<AdamW> {
    return restore(engine, values, state);
}

template<TrainingValue T>
template<typename Engine, typename P>
auto AdamW<T>::restore(const Engine& engine, std::span<const P> params, const AdamWState<T>& state) -> EngineResult<AdamW> {
    for (std::size_t i = 1; i < state.no_decay.size(); ++i) {
        if (state.no_decay[i - 1] >= state.no_decay[i]) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
    }
    const auto value_of = [](const P& param) -> const Tensor<T>& {
        if constexpr (std::same_as<P, Tensor<T>>) {
            return param;
        } else {
            return param.value();
        }
    };
    auto remaining = state.moments.size();
    for (const auto& param : params) {
        const auto& value = value_of(param);
        if (!value.valid()) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_tensor});
        }
        const auto count = value.layout().shape().numel();
        if (count > remaining / 2) {
            return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
        }
        remaining -= 2 * count;
    }
    if (remaining != 0) {
        return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
    }
    if (!detail::valid_adamw_moments(state)) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto optimizer = bind(engine, params, state.config, state.no_decay);
    if (!optimizer) {
        return optimizer;
    }
    if (auto status = detail::AdamWOperations::write_moments(engine, optimizer->plan_, state.moments); !status) {
        return std::unexpected(status.error());
    }
    optimizer->steps_ = state.step;
    return optimizer;
}

template<TrainingValue T>
template<detail::ReadsAdamWState<T> Engine>
EngineResult<AdamWState<T>> AdamW<T>::state(const Engine& engine, std::span<const Tensor<T>> values) const {
    AdamWState<T> snapshot{config_, steps_};
    auto moments = detail::AdamWOperations::read_moments(engine, plan_, values, snapshot.no_decay);
    if (!moments) {
        return std::unexpected(moments.error());
    }
    snapshot.moments = std::move(*moments);
    if (!detail::valid_adamw_moments(snapshot)) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return snapshot;
}

template<TrainingValue T>
const AdamWConfig& AdamW<T>::config() const & noexcept {
    return config_;
}

template<TrainingValue T>
std::size_t AdamW<T>::step_count() const noexcept {
    return steps_;
}

template<TrainingValue T>
template<detail::AdamWStep<T> Engine>
EngineResult<void> AdamW<T>::step(const Engine& engine) {
    return update(engine, {});
}

template<TrainingValue T>
template<detail::AdamWStep<T> Engine>
EngineResult<void> AdamW<T>::step(const Engine& engine, std::span<const Tensor<T>> gradients) {
    if (gradients.size() != plan_.size()) {
        return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
    }
    return update(engine, gradients);
}

template<TrainingValue T>
template<typename Engine>
EngineResult<void> AdamW<T>::update(const Engine& engine, std::span<const Tensor<T>> gradients) {
    if (plan_.size() == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (steps_ == std::numeric_limits<std::size_t>::max()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    // 用实际参与计算的 beta 求 1 - beta^t。接近 1 时避免直接相减损失精度。
    const auto correction = [next = steps_ + 1](scalar_type beta) {
        using Wide = std::common_type_t<double, scalar_type>;
        if (beta == 0) {
            return scalar_type{1};
        }
        return static_cast<scalar_type>(-std::expm1(static_cast<Wide>(next) * std::log(static_cast<Wide>(beta))));
    };
    auto factors = coefficients_;
    factors.correction1 = correction(factors.beta1);
    factors.correction2 = correction(factors.beta2);
    if constexpr (detail::SupportsAdamWPlan<Engine, T>) {
        if (auto status = engine.adamw_multi_inplace(plan_, gradients, factors); !status) {
            return status;
        }
    } else {
        if (auto status = detail::AdamWOperations::validate(engine, plan_, gradients); !status) {
            return status;
        }
        if (auto status = detail::AdamWOperations::apply(engine, plan_, gradients, factors); !status) {
            return status;
        }
    }
    ++steps_;
    return {};
}

} // namespace neuralforge
