#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/initializer.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/parameter.h>
#include <neuralforge/nn/relu.h>
#include <neuralforge/nn/softmax.h>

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

template<typename E, typename T>
concept ChecksModel = ChecksMatrix<E, T> && requires(const E& engine) {
    { engine.valid() } -> std::same_as<bool>;
};

template<typename E, typename T>
concept BuildsSequential = ChecksModel<E, T> && requires(const E& engine, std::size_t n, std::mt19937_64& rng) {
    Linear<T>::create(engine, n, n, HeNormal{}, Zeros{}, rng);
    Linear<T>::create(engine, n, n, XavierUniform{}, Zeros{}, rng);
};

// 前向和反向各自访问运行时层序列中的全部候选类型。
template<typename E, typename T>
concept SequentialForward = requires(const E& engine, const Tensor<T>& x, const Linear<T>& linear) {
    linear.forward(engine, x);
    ReLU<T>{}.forward(engine, x);
    Softmax<T>{}.forward(engine, x);
};

template<typename E, typename T>
concept SequentialBackward = requires(const E& engine, const Tensor<T>& x, const Linear<T>& linear) {
    linear.backward(engine, x, x);
    linear.backward_parameters(engine, x, x);
    ReLU<T>{}.backward(engine, x, x);
    Softmax<T>{}.backward(engine, x, x);
};

// 组装期间借用已有层。组装后模型持有层对象，参数存储仍与原层共享。
template<TrainingValue T>
using BoundLinear = std::reference_wrapper<const Linear<T>>;

template<TrainingValue T>
using SequentialSpec = std::variant<LinearSpec, ReLU<T>, Softmax<T>, BoundLinear<T>>;

template<TrainingValue T>
using SequentialLayer = std::variant<Linear<T>, ReLU<T>, Softmax<T>>;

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
    using Layer = detail::SequentialLayer<T>;
    using Parameters = std::vector<Parameter<T>>;
    using Gradients = SequentialGradients<T>;
    using TrainingPass = SequentialTrainingPass<T>;

    // 接受 LinearSpec、已构造的 Linear<T>、ReLU<T> 和 Softmax<T>。至少需要一层。
    template<detail::BuildsSequential<T> Engine, typename... Specs>
    requires (std::constructible_from<detail::SequentialSpec<T>, const Specs&> && ...)
    [[nodiscard]] static EngineResult<Sequential> create(const Engine& engine, const Specs&... specs);

    // 仅 LinearSpec 消耗随机数。后接 ReLU 用 He 正态，其余用 Xavier 均匀，偏置全零。
    template<detail::BuildsSequential<T> Engine, typename... Specs>
    requires (std::constructible_from<detail::SequentialSpec<T>, const Specs&> && ...)
    [[nodiscard]] static EngineResult<Sequential> create(const Engine& engine, std::mt19937_64& rng, const Specs&... specs);

    // 按给定顺序复制非空层序列，校验引擎归属和特征数。共享已有参数存储，不消耗随机数。
    template<detail::BuildsSequential<T> Engine>
    [[nodiscard]] static EngineResult<Sequential> from_layers(const Engine& engine, std::span<const Layer> layers);

    // 只读视图借用网络结构，最后一个共享所有者释放时失效。移走后的模型返回空视图。
    [[nodiscard]] std::span<const Layer> layers() const & noexcept;
    std::span<const Layer> layers() const && = delete;

    // 顺序为 W1、b1、W2、b2……。同一组参数须连续且互不重叠，每次调用共享参数值并创建独立零梯度。
    template<typename Engine>
    requires detail::ChecksModel<Engine, T> && detail::BindsParameters<Engine, T>
    [[nodiscard]] EngineResult<Parameters> make_parameters(const Engine& engine) const;

    // 按相同顺序取得共享参数值的张量句柄，保留原布局，不分配梯度。
    template<detail::ChecksModel<T> Engine>
    [[nodiscard]] EngineResult<std::vector<Tensor<T>>> parameter_values(const Engine& engine) const;

    // 推理仅返回最终输出。引擎支持时融合相邻的 Linear 和 ReLU，保留原始层序列。
    template<detail::SequentialForward<T> Engine>
    [[nodiscard]] EngineResult<Tensor<T>> forward(const Engine& engine, const Tensor<T>& input) const;

    // 按层缓存反向所需的张量。反向完成前须保持输入和参数的共享存储内容不变。
    template<detail::SequentialForward<T> Engine>
    [[nodiscard]] EngineResult<TrainingPass> forward_train(const Engine& engine, const Tensor<T>& input) const;

    // dy 与输出同形。返回本次的输入梯度和参数梯度，由训练循环决定何时累加、更新。
    template<detail::SequentialBackward<T> Engine>
    [[nodiscard]] EngineResult<Gradients> backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const;

    // 使用同一训练缓存，按 make_parameters() 的顺序返回参数梯度，省去首个 Linear 的输入梯度。
    template<detail::SequentialBackward<T> Engine>
    [[nodiscard]] EngineResult<std::vector<Tensor<T>>> backward_parameters(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const;

private:
    using Network = detail::SequentialNetwork<T>;

    explicit Sequential(std::shared_ptr<const Network> network) noexcept;

    template<typename Engine>
    static EngineResult<Sequential> build(const Engine& engine, std::mt19937_64& rng, std::span<const detail::SequentialSpec<T>> plan);

    template<typename Engine>
    EngineResult<Tensor<T>> run(const Engine& engine, const Tensor<T>& input, std::vector<Tensor<T>>* inputs) const;

    template<typename Engine>
    EngineResult<std::vector<Tensor<T>>> run_backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy, std::optional<Tensor<T>>* dx) const;

    template<typename U, typename Bind>
    EngineResult<std::vector<U>> collect_parameters(Bind&& bind) const;

    std::shared_ptr<const Network> network_;
};

// 仅创建它的模型及共享副本可使用这次前向的缓存。
template<TrainingValue T>
class SequentialTrainingPass {
public:
    SequentialTrainingPass(SequentialTrainingPass&&) noexcept = default;
    SequentialTrainingPass& operator=(SequentialTrainingPass&& other) noexcept;

    Tensor<T> output;

private:
    friend class Sequential<T>;
    using Network = detail::SequentialNetwork<T>;

    SequentialTrainingPass(std::shared_ptr<const Network> owner, std::vector<Tensor<T>> inputs, Tensor<T> y) noexcept;

    std::shared_ptr<const Network> owner_;
    std::vector<Tensor<T>> inputs_;
};

namespace detail {

// 在分配权重、推进随机流之前检查整条链。激活层保持特征数。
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
        } else if (const auto* linear = std::get_if<LinearSpec>(&spec)) {
            dims = *linear;
        } else {
            continue;
        }
        if (dims.in == 0 || dims.out == 0 || (width != 0 && width != dims.in)) {
            return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
        }
        width = dims.out;
    }
    return {};
}

template<TrainingValue T, typename Engine>
[[nodiscard]] EngineResult<SequentialLayer<T>> create_layer(const Engine& engine, std::mt19937_64& rng, const SequentialSpec<T>& spec, bool followed_by_relu) {
    return std::visit([&]<typename S>(const S& value) -> EngineResult<SequentialLayer<T>> {
        if constexpr (std::same_as<S, LinearSpec>) {
            return followed_by_relu
                ? Linear<T>::create(engine, value.in, value.out, HeNormal{}, Zeros{}, rng)
                : Linear<T>::create(engine, value.in, value.out, XavierUniform{}, Zeros{}, rng);
        } else if constexpr (std::same_as<S, BoundLinear<T>>) {
            return value.get();
        } else {
            return value;
        }
    }, spec);
}

} // namespace detail

template<TrainingValue T>
SequentialTrainingPass<T>::SequentialTrainingPass(std::shared_ptr<const Network> owner, std::vector<Tensor<T>> inputs, Tensor<T> y) noexcept
    : output(std::move(y)), owner_(std::move(owner)), inputs_(std::move(inputs)) {}

template<TrainingValue T>
SequentialTrainingPass<T>& SequentialTrainingPass<T>::operator=(SequentialTrainingPass&& other) noexcept {
    if (this != &other) {
        output = std::move(other.output);
        owner_ = std::move(other.owner_);
        inputs_ = std::move(other.inputs_);
    }
    return *this;
}

template<TrainingValue T>
Sequential<T>::Sequential(std::shared_ptr<const Network> network) noexcept : network_(std::move(network)) {}

template<TrainingValue T>
template<detail::BuildsSequential<T> Engine, typename... Specs>
requires (std::constructible_from<detail::SequentialSpec<T>, const Specs&> && ...)
EngineResult<Sequential<T>> Sequential<T>::create(const Engine& engine, const Specs&... specs) {
    return create(engine, default_initializer_rng(), specs...);
}

template<TrainingValue T>
template<detail::BuildsSequential<T> Engine, typename... Specs>
requires (std::constructible_from<detail::SequentialSpec<T>, const Specs&> && ...)
EngineResult<Sequential<T>> Sequential<T>::create(const Engine& engine, std::mt19937_64& rng, const Specs&... specs) {
    using Spec = detail::SequentialSpec<T>;
    const std::array<Spec, sizeof...(Specs)> plan{Spec{specs}...};
    return build(engine, rng, plan);
}

template<TrainingValue T>
template<detail::BuildsSequential<T> Engine>
EngineResult<Sequential<T>> Sequential<T>::from_layers(const Engine& engine, std::span<const Layer> layers) {
    try {
        std::vector<detail::SequentialSpec<T>> plan;
        plan.reserve(layers.size());
        for (const auto& layer : layers) {
            if (layer.valueless_by_exception()) {
                return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
            }
            std::visit([&](const auto& value) { plan.emplace_back(value); }, layer);
        }
        return build(engine, default_initializer_rng(), plan);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
auto Sequential<T>::layers() const & noexcept -> std::span<const Layer> {
    if (!network_) {
        return {};
    }
    return network_->layers;
}

template<TrainingValue T>
template<typename Engine>
EngineResult<Sequential<T>> Sequential<T>::build(const Engine& engine, std::mt19937_64& rng, std::span<const detail::SequentialSpec<T>> plan) {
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
requires detail::ChecksModel<Engine, T> && detail::BindsParameters<Engine, T>
auto Sequential<T>::make_parameters(const Engine& engine) const -> EngineResult<Parameters> {
    if (!engine.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    return collect_parameters<Parameter<T>>([&](const Tensor<T>& value, std::span<const Parameter<T>> bound) -> EngineResult<Parameter<T>> {
        // 每个位置有独立梯度，重复绑定同一元素会使优化器在一次迭代中多次更新它。
        for (const auto& param : bound) {
            if (auto status = engine.check_disjoint(param.value(), value); !status) {
                return std::unexpected(status.error());
            }
        }
        return Parameter<T>::from_matrix(engine, value);
    });
}

template<TrainingValue T>
template<detail::ChecksModel<T> Engine>
EngineResult<std::vector<Tensor<T>>> Sequential<T>::parameter_values(const Engine& engine) const {
    if (!engine.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    return collect_parameters<Tensor<T>>([&](const Tensor<T>& value, std::span<const Tensor<T>>) -> EngineResult<Tensor<T>> {
        if (auto status = engine.check_matrix(value); !status) {
            return std::unexpected(status.error());
        }
        return value;
    });
}

template<TrainingValue T>
template<typename U, typename Bind>
EngineResult<std::vector<U>> Sequential<T>::collect_parameters(Bind&& bind) const {
    if (!network_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    try {
        std::vector<U> params;
        params.reserve(network_->parameter_count);
        for (const auto& node : network_->layers) {
            const auto* linear = std::get_if<Linear<T>>(&node);
            if (!linear) {
                continue;
            }
            for (const auto* value : std::array{&linear->weight(), &linear->bias()}) {
                auto bound = bind(*value, params);
                if (!bound) {
                    return std::unexpected(bound.error());
                }
                params.push_back(std::move(*bound));
            }
        }
        return params;
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<detail::SequentialForward<T> Engine>
EngineResult<Tensor<T>> Sequential<T>::forward(const Engine& engine, const Tensor<T>& input) const {
    return run(engine, input, nullptr);
}

template<TrainingValue T>
template<detail::SequentialForward<T> Engine>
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
EngineResult<Tensor<T>> Sequential<T>::run(const Engine& engine, const Tensor<T>& input, std::vector<Tensor<T>>* inputs) const {
    if (!network_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    try {
        Tensor<T> x = input;
        const auto& layers = network_->layers;
        if (inputs) {
            inputs->reserve(layers.size());
        }
        for (std::size_t i = 0; i < layers.size(); ++i) {
            bool fused_relu = false;
            auto y = std::visit([&](const auto& layer) {
                if constexpr (requires { layer.forward_relu(engine, x); }) {
                    // 训练时末层 ReLU 必须保留独立的输入，避免改写 pass.output 影响反向。
                    if (i + 1 < layers.size() && std::holds_alternative<ReLU<T>>(layers[i + 1]) && (!inputs || i + 2 < layers.size())) {
                        fused_relu = true;
                        return layer.forward_relu(engine, x);
                    }
                }
                return layer.forward(engine, x);
            }, layers[i]);
            if (!y) {
                return std::unexpected(y.error());
            }
            if (inputs) {
                inputs->push_back(std::move(x));
                if (fused_relu) {
                    // ReLU 的输出保留正值与 NaN 的位置，可兼作该层的反向掩码。
                    inputs->push_back(*y);
                }
            }
            x = std::move(*y);
            if (fused_relu) {
                ++i;
            }
        }
        return x;
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T>
template<detail::SequentialBackward<T> Engine>
auto Sequential<T>::backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const
    -> EngineResult<Gradients> {
    std::optional<Tensor<T>> dx;
    auto dparams = run_backward(engine, pass, dy, &dx);
    if (!dparams) {
        return std::unexpected(dparams.error());
    }
    return Gradients{std::move(*dx), std::move(*dparams)};
}

template<TrainingValue T>
template<detail::SequentialBackward<T> Engine>
EngineResult<std::vector<Tensor<T>>> Sequential<T>::backward_parameters(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy) const {
    return run_backward(engine, pass, dy, nullptr);
}

template<TrainingValue T>
template<typename Engine>
EngineResult<std::vector<Tensor<T>>> Sequential<T>::run_backward(const Engine& engine, const TrainingPass& pass, const Tensor<T>& dy, std::optional<Tensor<T>>* dx) const {
    if (!network_ || pass.owner_ != network_ || pass.inputs_.size() != network_->layers.size()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    try {
        Tensor<T> gradient = dy;
        std::vector<Tensor<T>> dparams;
        dparams.reserve(network_->parameter_count);
        // 反向先存 db 再存 dw，最后整体反转得到与参数一致的顺序。
        const auto append = [&](Tensor<T>& dw, Tensor<T>& db) {
            dparams.push_back(std::move(db));
            dparams.push_back(std::move(dw));
        };
        for (std::size_t i = network_->layers.size(); i > 0; --i) {
            const auto& node = network_->layers[i - 1];
            const auto& x = pass.inputs_[i - 1];
            // 仅剩首个 Linear 的两个参数时，更早的激活层也无需传播梯度。
            if (const auto* linear = std::get_if<Linear<T>>(&node); linear && !dx && dparams.size() + 2 == network_->parameter_count) {
                auto g = linear->backward_parameters(engine, x, gradient);
                if (!g) {
                    return std::unexpected(g.error());
                }
                auto& [dw, db] = *g;
                append(dw, db);
                break;
            }
            auto previous = std::visit([&]<typename L>(const L& layer) -> EngineResult<Tensor<T>> {
                auto g = layer.backward(engine, x, gradient);
                if constexpr (std::same_as<L, Linear<T>>) {
                    if (!g) {
                        return std::unexpected(g.error());
                    }
                    append(g->dw, g->db);
                    return std::move(g->dx);
                } else {
                    return g;
                }
            }, node);
            if (!previous) {
                return std::unexpected(previous.error());
            }
            gradient = std::move(*previous);
        }
        if (dx) {
            dx->emplace(std::move(gradient));
        }
        std::reverse(dparams.begin(), dparams.end());
        return dparams;
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

} // namespace neuralforge
