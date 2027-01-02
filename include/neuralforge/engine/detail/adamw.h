#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <initializer_list>
#include <new>
#include <span>
#include <utility>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/detail/tensor_interval.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge::detail {

template<std::floating_point Acc>
[[nodiscard]] bool valid_adamw_update(const AdamWUpdate<Acc>& update) noexcept {
    return update.beta1 >= 0 && update.beta1 < 1 && update.beta2 >= 0 && update.beta2 < 1 &&
           update.correction1 > 0 && update.correction1 <= 1 && update.correction2 > 0 && update.correction2 <= 1 &&
           update.learning_rate > 0 && std::isfinite(update.learning_rate) && update.epsilon > 0 && std::isfinite(update.epsilon) &&
           update.decay_factor <= 1 && std::isfinite(update.decay_factor);
}

// 内置引擎与仅提供单张量原语的外部引擎共用绑定、整组预检和逐项回退逻辑。
struct AdamWOperations {
    template<TrainingValue T, typename Engine>
    [[nodiscard]] static EngineResult<AdamWPlan<T>> prepare(const Engine& engine, std::span<const AdamWBinding<T>> bindings);

    template<TrainingValue T, typename Engine>
    [[nodiscard]] static EngineResult<void> validate(const Engine& engine, const AdamWPlan<T>& plan, std::span<const Tensor<T>> gradients);

    template<TrainingValue T, typename Engine>
    [[nodiscard]] static EngineResult<void> apply(const Engine& engine, AdamWPlan<T>& plan, std::span<const Tensor<T>> gradients, AdamWUpdate<accumulator_t<T>> update);

    template<TrainingValue T, typename Engine>
    [[nodiscard]] static EngineResult<std::vector<accumulator_t<T>>> read_moments(const Engine& engine, const AdamWPlan<T>& plan, std::span<const Tensor<T>> values, std::vector<std::size_t>& no_decay);

    template<TrainingValue T, typename Engine>
    [[nodiscard]] static EngineResult<void> write_moments(const Engine& engine, AdamWPlan<T>& plan, std::span<const accumulator_t<T>> data);

private:
    template<TrainingValue T, typename Engine>
    [[nodiscard]] static EngineResult<void> check_gradient(const Engine& engine, const AdamWPlan<T>& plan, const Tensor<T>& value, const Tensor<T>& gradient);
};

template<TrainingValue T, typename Engine>
EngineResult<void> AdamWOperations::check_gradient(const Engine& engine, const AdamWPlan<T>& plan, const Tensor<T>& value, const Tensor<T>& gradient) {
    if (auto status = engine.check_disjoint(value, gradient); !status) {
        return status;
    }
    // 空梯度没有地址区间，与非空参数必然不同形。
    const auto& shape = gradient.layout().shape();
    if (!plan.writes_.empty() && !shape.empty() && TensorInterval(gradient).overlaps_any(plan.writes_)) {
        return std::unexpected(EngineError{EngineErrorCode::overlapping_write});
    }
    if (shape != value.layout().shape()) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    return {};
}

template<TrainingValue T, typename Engine>
EngineResult<AdamWPlan<T>> AdamWOperations::prepare(const Engine& engine, std::span<const AdamWBinding<T>> bindings) {
    AdamWPlan<T> plan;
    if (bindings.empty()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (bindings.size() > plan.bindings_.max_size() || bindings.size() > plan.moments_.max_size() ||
        bindings.size() > plan.writes_.max_size()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    const bool bound = bindings.front().gradient.has_value();
    for (const auto& binding : bindings) {
        if (binding.gradient.has_value() != bound) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        if (!binding.value.valid()) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_tensor});
        }
        const auto& shape = binding.value.layout().shape();
        if (shape.empty()) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        if (auto status = engine.check_compute_input(binding.value, shape.rank()); !status) {
            return std::unexpected(status.error());
        }
        if (!binding.value.layout().is_contiguous()) {
            return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
        }
    }
    try {
        // 仅排序可写区间。绑定顺序、免衰减下标及允许相互重叠的只读梯度保持原样。
        if (bindings.size() > 1) {
            auto& writes = plan.writes_;
            writes.reserve(bindings.size());
            for (const auto& binding : bindings) {
                writes.emplace_back(binding.value);
            }
            std::sort(writes.begin(), writes.end());
            for (std::size_t i = 1; i < writes.size(); ++i) {
                if (writes[i - 1].overlaps(writes[i])) {
                    return std::unexpected(EngineError{EngineErrorCode::overlapping_write});
                }
            }
        }
        if (bound) {
            for (const auto& binding : bindings) {
                if (auto status = check_gradient(engine, plan, binding.value, *binding.gradient); !status) {
                    return std::unexpected(status.error());
                }
            }
        }
        plan.bindings_.assign(bindings.begin(), bindings.end());
        plan.moments_.reserve(bindings.size());
        for (const auto& binding : bindings) {
            const auto& shape = binding.value.layout().shape();
            auto first = engine.template zeros<accumulator_t<T>>(shape);
            if (!first) {
                return std::unexpected(first.error());
            }
            auto second = engine.template zeros<accumulator_t<T>>(shape);
            if (!second) {
                return std::unexpected(second.error());
            }
            plan.moments_.push_back({std::move(*first), std::move(*second)});
        }
        return plan;
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T, typename Engine>
EngineResult<void> AdamWOperations::validate(const Engine& engine, const AdamWPlan<T>& plan, std::span<const Tensor<T>> gradients) {
    if (plan.size() == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (gradients.empty()) {
        // 绑定和矩都由计划持有，检查首项即可确认仍由原上下文执行。
        const auto& first = plan.bindings_.front();
        if (!first.gradient) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        return engine.check_disjoint(first.value, *first.gradient);
    }
    if (gradients.size() != plan.size()) {
        return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
    }
    for (std::size_t i = 0; i < gradients.size(); ++i) {
        const auto& value = plan.bindings_[i].value;
        if (auto status = check_gradient(engine, plan, value, gradients[i]); !status) {
            return status;
        }
    }
    return {};
}

template<TrainingValue T, typename Engine>
EngineResult<void> AdamWOperations::apply(const Engine& engine, AdamWPlan<T>& plan, std::span<const Tensor<T>> gradients, AdamWUpdate<accumulator_t<T>> update) {
    const auto decay = update.decay_factor;
    for (std::size_t i = 0; i < plan.size(); ++i) {
        auto& binding = plan.bindings_[i];
        const auto& gradient = gradients.empty() ? *binding.gradient : gradients[i];
        update.decay_factor = binding.decay ? decay : accumulator_t<T>{1};
        if (auto status = engine.adamw_inplace(binding.value, gradient, plan.moments_[i], update); !status) {
            return status;
        }
    }
    return {};
}

template<TrainingValue T, typename Engine>
EngineResult<std::vector<accumulator_t<T>>> AdamWOperations::read_moments(const Engine& engine, const AdamWPlan<T>& plan, std::span<const Tensor<T>> values, std::vector<std::size_t>& no_decay) try {
    if (plan.size() == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (values.size() != plan.size()) {
        return std::unexpected(EngineError{EngineErrorCode::element_count_mismatch});
    }
    std::vector<accumulator_t<T>> data;
    std::size_t count = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto& bound = plan.bindings_[i].value;
        const auto& value = values[i];
        const auto& shape = bound.layout().shape();
        if (auto status = engine.check_compute_input(value, shape.rank()); !status) {
            return std::unexpected(status.error());
        }
        if (value.layout().shape() != shape) {
            return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
        }
        // 连续、同形且起点相同的两个区间还须属于同一分配，避免把另一个模型的权重和这些矩配对。
        if (!value.layout().is_contiguous() || value.layout().offset() != bound.layout().offset() ||
            !TensorInterval(value).overlaps(TensorInterval(bound))) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
        if (shape.numel() > data.max_size() / 2 - count) {
            return std::unexpected(EngineError{EngineErrorCode::size_overflow});
        }
        count += shape.numel();
    }
    data.resize(2 * count);
    auto remaining = std::span{data};
    for (const auto member : {&AdamWMoments<T>::first, &AdamWMoments<T>::second}) {
        for (const auto& moments : plan.moments_) {
            const auto& tensor = moments.*member;
            const auto size = tensor.layout().shape().numel();
            if (auto status = engine.read(tensor, remaining.first(size)); !status) {
                return std::unexpected(status.error());
            }
            remaining = remaining.subspan(size);
        }
    }
    no_decay.clear();
    for (std::size_t i = 0; i < plan.size(); ++i) {
        if (!plan.bindings_[i].decay) {
            no_decay.push_back(i);
        }
    }
    return data;
} catch (const std::bad_alloc&) {
    return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
}

template<TrainingValue T, typename Engine>
EngineResult<void> AdamWOperations::write_moments(const Engine& engine, AdamWPlan<T>& plan, std::span<const accumulator_t<T>> data) try {
    // 只写入已有存储，融合计划可能已缓存矩缓冲区的设备地址。
    std::vector<Tensor<accumulator_t<T>>> tensors;
    if (plan.size() > tensors.max_size() / 2) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    tensors.reserve(plan.size() * 2);
    for (const auto member : {&AdamWMoments<T>::first, &AdamWMoments<T>::second}) {
        for (const auto& moments : plan.moments_) {
            tensors.push_back(moments.*member);
        }
    }
    return engine.write_many(std::span{tensors}, data);
} catch (const std::bad_alloc&) {
    return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
}

} // namespace neuralforge::detail
