#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <new>
#include <random>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/parameter.h>
#include <neuralforge/nn/relu.h>

namespace neuralforge {

struct LinearSpec {
    std::size_t in{};
    std::size_t out{};
};

template<TrainingValue T>
struct SequentialGradients {
    Tensor<T> dx;                     // 与模型输入同形
    std::vector<Tensor<T>> dparams;   // 与 make_parameters() 的顺序一致
};

template<TrainingValue T>
class SequentialTrainingPass;

namespace detail {

// 组装期间借用已有层。组装后模型持有层对象，参数存储仍与原层共享。
template<TrainingValue T>
using BoundLinear = std::reference_wrapper<const Linear<T>>;

template<TrainingValue T>
using SequentialSpec = std::variant<LinearSpec, ReLU<T>, BoundLinear<T>>;

template<TrainingValue T>
using SequentialLayer = std::variant<Linear<T>, ReLU<T>>;

template<TrainingValue T>
struct SequentialNetwork {
    std::vector<SequentialLayer<T>> layers;
    std::size_t parameter_count = 0;
};

} // namespace detail

// 每列一个样本。复制模型共享网络结构和参数存储，训练缓存按前向调用独立创建。
template<TrainingValue T>
class Sequential {
public:
    using value_type = T;
    using Parameters = std::vector<Parameter<T>>;
    using Gradients = SequentialGradients<T>;
    using TrainingPass = SequentialTrainingPass<T>;

    // 接受 LinearSpec、已构造的 Linear<T> 和 ReLU<T>。至少需要一层。
    template<typename Engine, typename... Specs>
    requires (std::constructible_from<detail::SequentialSpec<T>, const Specs&> && ...)
    [[nodiscard]] static EngineResult<Sequential> create(const Engine& engine, const Specs&... specs);

    // 仅 LinearSpec 消耗随机数。后接 ReLU 用 He 正态，其余用 Xavier 均匀，偏置全零。
    template<typename Engine, typename... Specs>
    requires (std::constructible_from<detail::SequentialSpec<T>, const Specs&> && ...)
    [[nodiscard]] static EngineResult<Sequential> create(
        const Engine& engine, std::mt19937_64& rng, const Specs&... specs);

    // 顺序为 W1、b1、W2、b2……。每次调用共享参数值并创建独立零梯度。
    template<typename Engine>
    [[nodiscard]] EngineResult<Parameters> make_parameters(const Engine& engine) const;

    // 推理仅返回最终输出，不保留中间张量。
    template<typename Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<T>& input) const;

    // 缓存每层的输入。反向完成前须保持输入和参数的共享存储内容不变。
    template<typename Engine>
    [[nodiscard]] EngineResult<TrainingPass> forward_train(const Engine& engine, const Tensor<T>& input) const;

    // dy 与输出同形。返回本次的输入梯度和参数梯度，由训练循环决定何时累加、更新。
    template<typename Engine>
    [[nodiscard]] EngineResult<Gradients> backward(
        const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const;

private:
    using Network = detail::SequentialNetwork<T>;

    explicit Sequential(std::shared_ptr<const Network> network) noexcept;

    template<typename Engine>
    static EngineResult<Sequential> build(
        const Engine& engine, std::mt19937_64& rng, std::span<const detail::SequentialSpec<T>> plan);

    template<typename Engine>
    EngineResult<Tensor<T>> run(
        const Engine& engine, const Tensor<T>& input, std::vector<Tensor<T>>* inputs) const;

    std::shared_ptr<const Network> network_;
};

// 仅创建它的模型及共享副本可使用这次前向的缓存。
template<TrainingValue T>
class SequentialTrainingPass {
public:
    SequentialTrainingPass(SequentialTrainingPass&&) noexcept = default;
    SequentialTrainingPass& operator=(SequentialTrainingPass&&) noexcept = default;

    Tensor<T> output;

private:
    friend class Sequential<T>;
    using Network = detail::SequentialNetwork<T>;

    SequentialTrainingPass(std::shared_ptr<const Network> owner, std::vector<Tensor<T>> inputs, Tensor<T> y) noexcept
        : output(std::move(y)), owner_(std::move(owner)), inputs_(std::move(inputs)) {}

    std::shared_ptr<const Network> owner_;
    std::vector<Tensor<T>> inputs_;
};

namespace detail {

// 在分配权重、推进随机流之前检查整条链。ReLU 保持特征数。
template<TrainingValue T, typename Engine>
[[nodiscard]] EngineResult<void> validate_plan(const Engine& engine, std::span<const SequentialSpec<T>> plan) {
    if (plan.empty()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (!engine.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }

    std::size_t width = 0;
    for (const auto& spec : plan) {
        if (std::holds_alternative<ReLU<T>>(spec)) {
            continue;
        }
        LinearSpec dims;
        if (const auto* bound = std::get_if<BoundLinear<T>>(&spec)) {
            const auto& layer = bound->get();
            if (auto status = engine.check_matrix(layer.weight()); !status) {
                return std::unexpected(status.error());
            }
            if (auto status = engine.check_matrix(layer.bias()); !status) {
                return std::unexpected(status.error());
            }
            const auto w = layer.weight().layout().shape().dimensions();
            dims = {w[1], w[0]};
        } else {
            dims = std::get<LinearSpec>(spec);
        }
        if (dims.in == 0 || dims.out == 0 || (width != 0 && width != dims.in)) {
            return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
        }
        width = dims.out;
    }
    return {};
}

template<TrainingValue T, typename Engine>
[[nodiscard]] EngineResult<SequentialLayer<T>> create_layer(
    const Engine& engine, std::mt19937_64& rng, const SequentialSpec<T>& spec, bool followed_by_relu) {
    if (std::holds_alternative<ReLU<T>>(spec)) {
        return ReLU<T>{};
    }
    if (const auto* bound = std::get_if<BoundLinear<T>>(&spec)) {
        return bound->get();
    }
    const auto dims = std::get<LinearSpec>(spec);
    return followed_by_relu
        ? Linear<T>::create(engine, dims.in, dims.out, HeNormal{}, Zeros{}, rng)
        : Linear<T>::create(engine, dims.in, dims.out, XavierUniform{}, Zeros{}, rng);
}

} // namespace detail

template<TrainingValue T>
Sequential<T>::Sequential(std::shared_ptr<const Network> network) noexcept : network_(std::move(network)) {}

template<TrainingValue T>
template<typename Engine, typename... Specs>
requires (std::constructible_from<detail::SequentialSpec<T>, const Specs&> && ...)
EngineResult<Sequential<T>> Sequential<T>::create(const Engine& engine, const Specs&... specs) {
    return create(engine, default_initializer_rng(), specs...);
}

template<TrainingValue T>
template<typename Engine, typename... Specs>
requires (std::constructible_from<detail::SequentialSpec<T>, const Specs&> && ...)
EngineResult<Sequential<T>> Sequential<T>::create(
    const Engine& engine, std::mt19937_64& rng, const Specs&... specs) {
    using Spec = detail::SequentialSpec<T>;
    const std::array<Spec, sizeof...(Specs)> plan{Spec{specs}...};
    return build(engine, rng, plan);
}

template<TrainingValue T>
template<typename Engine>
EngineResult<Sequential<T>> Sequential<T>::build(
    const Engine& engine, std::mt19937_64& rng, std::span<const detail::SequentialSpec<T>> plan) {
    if (auto status = detail::validate_plan<T>(engine, plan); !status) {
        return std::unexpected(status.error());
    }

    try {
        auto network = std::make_shared<Network>();
        network->layers.reserve(plan.size());
        for (std::size_t i = 0; i < plan.size(); ++i) {
            const bool followed_by_relu = i + 1 < plan.size() && std::holds_alternative<ReLU<T>>(plan[i + 1]);
            auto layer = detail::create_layer<T>(engine, rng, plan[i], followed_by_relu);
            if (!layer) {
                return std::unexpected(layer.error());
            }
            if (std::holds_alternative<Linear<T>>(*layer)) {
                network->parameter_count += 2;
            }
            network->layers.push_back(std::move(*layer));
        }
        return Sequential(std::move(network));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<typename Engine>
auto Sequential<T>::make_parameters(const Engine& engine) const -> EngineResult<Parameters> {
    if (!network_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    try {
        Parameters params;
        params.reserve(network_->parameter_count);
        for (const auto& node : network_->layers) {
            const auto* linear = std::get_if<Linear<T>>(&node);
            if (!linear) {
                continue;
            }
            auto pair = linear->make_parameters(engine);
            if (!pair) {
                return std::unexpected(pair.error());
            }
            for (auto& p : *pair) {
                params.push_back(std::move(p));
            }
        }
        return params;
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<typename Engine>
EngineResult<Tensor<T>> Sequential<T>::forward(const Engine& engine, const Tensor<T>& input) const {
    return run(engine, input, nullptr);
}

template<TrainingValue T>
template<typename Engine>
auto Sequential<T>::forward_train(const Engine& engine, const Tensor<T>& input) const -> EngineResult<TrainingPass> {
    std::vector<Tensor<T>> inputs;
    auto y = run(engine, input, &inputs);
    if (!y) {
        return std::unexpected(y.error());
    }
    return TrainingPass(network_, std::move(inputs), std::move(*y));
}

template<TrainingValue T>
template<typename Engine>
EngineResult<Tensor<T>> Sequential<T>::run(
    const Engine& engine, const Tensor<T>& input, std::vector<Tensor<T>>* inputs) const {
    if (!network_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    try {
        Tensor<T> x = input;
        if (inputs) {
            inputs->reserve(network_->layers.size());
        }
        for (const auto& node : network_->layers) {
            auto y = std::visit([&](const auto& layer) { return layer.forward(engine, x); }, node);
            if (!y) {
                return std::unexpected(y.error());
            }
            if (inputs) {
                inputs->push_back(std::move(x));
            }
            x = std::move(*y);
        }
        return x;
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<typename Engine>
auto Sequential<T>::backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const
    -> EngineResult<Gradients> {
    if (!network_ || pass.owner_ != network_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    try {
        Gradients result{dy, {}};
        result.dparams.reserve(network_->parameter_count);
        for (std::size_t i = network_->layers.size(); i > 0; --i) {
            const auto& node = network_->layers[i - 1];
            const auto& x = pass.inputs_[i - 1];
            if (const auto* linear = std::get_if<Linear<T>>(&node)) {
                auto g = linear->backward(engine, x, result.dx);
                if (!g) {
                    return std::unexpected(g.error());
                }
                // 反向先存 db 再存 dw，最后整体反转得到与参数一致的顺序。
                result.dparams.push_back(std::move(g->db));
                result.dparams.push_back(std::move(g->dw));
                result.dx = std::move(g->dx);
            } else {
                auto dx = std::get<ReLU<T>>(node).backward(engine, x, result.dx);
                if (!dx) {
                    return std::unexpected(dx.error());
                }
                result.dx = std::move(*dx);
            }
        }
        std::reverse(result.dparams.begin(), result.dparams.end());
        return result;
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

} // namespace neuralforge
