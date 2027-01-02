#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/core/context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/detail/tensor_interval.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

namespace detail {

struct EmbeddingGroups;
struct AdamWDevicePlan;
struct AdamWOperations;

// 分组索引与 ID 一起保留到最后一次反向结束。未选择分组归约时不分配索引。
struct EmbeddingSnapshot {
    Tensor<std::size_t> ids;
    std::size_t vocab_size;
    std::shared_ptr<const EmbeddingGroups> groups{};
};

} // namespace detail

// 一次校验后的独立快照。副本共享只读存储，不公开可复制成可写别名的 Tensor。
class EmbeddingIds final {
public:
    EmbeddingIds(const EmbeddingIds&) noexcept = default;
    EmbeddingIds(EmbeddingIds&&) noexcept = default;
    EmbeddingIds& operator=(const EmbeddingIds&) noexcept = default;
    EmbeddingIds& operator=(EmbeddingIds&&) noexcept = default;

private:
    template<typename Derived, DeviceContext Context>
    friend class detail::EngineBase;

    explicit EmbeddingIds(std::shared_ptr<const detail::EmbeddingSnapshot> snapshot) noexcept;

    std::shared_ptr<const detail::EmbeddingSnapshot> snapshot_;
};

inline EmbeddingIds::EmbeddingIds(std::shared_ptr<const detail::EmbeddingSnapshot> snapshot) noexcept
    : snapshot_(std::move(snapshot)) {}

// 每行缓存 C 个标准化特征和一个标准差倒数，反向无需再次读取原始输入。
template<TrainingValue T>
struct LayerNormTraining {
    Tensor<T> output;
    Tensor<accumulator_t<T>> cache;
};

template<TrainingValue T>
struct LayerNormGradients {
    Tensor<T> dx;
    std::array<Tensor<T>, 2> dparams;  // dgamma、dbeta，形状均为 [1,C]。
};

// AdamW 的两份持久状态与参数同形，半精度参数仍用 float 存储动量。
template<TrainingValue T>
struct AdamWMoments {
    Tensor<accumulator_t<T>> first;
    Tensor<accumulator_t<T>> second;
};

// 整组绑定累计梯度，或整组省略并在每次更新时传入梯度。张量与调用方共享存储。
template<TrainingValue T>
struct AdamWBinding {
    Tensor<T> value;
    std::optional<Tensor<T>> gradient{};
    bool decay = true;
};

// 一个计划只属于一个引擎上下文，独占两份矩，绑定后不再改变张量布局。
template<TrainingValue T>
class AdamWPlan final {
public:
    AdamWPlan(AdamWPlan&&) noexcept = default;
    AdamWPlan& operator=(AdamWPlan&&) noexcept = default;

    [[nodiscard]] std::size_t size() const noexcept;

private:
    template<typename Derived, DeviceContext Context>
    friend class detail::EngineBase;
    friend struct detail::AdamWOperations;
    friend class CpuEngine;
    friend class GpuEngine;

    // 按整组元素分块，仅记录每个块的起点，参数和梯度仍保留各自的存储。
    struct Block {
        std::size_t parameter;
        std::size_t offset;
    };

    AdamWPlan() = default;
    [[nodiscard]] bool fused() const noexcept;

    std::vector<AdamWBinding<T>> bindings_;
    std::vector<AdamWMoments<T>> moments_;
    std::vector<Block> host_blocks_;
    std::size_t host_elements_ = 0;
    std::shared_ptr<const detail::AdamWDevicePlan> device_;
    std::vector<detail::TensorInterval> writes_;
};

template<TrainingValue T>
std::size_t AdamWPlan<T>::size() const noexcept {
    return bindings_.size();
}

template<TrainingValue T>
bool AdamWPlan<T>::fused() const noexcept {
    return !host_blocks_.empty() || device_;
}

// 优化器按步计算系数。同一步中的全部张量使用相同的偏差修正分母。
template<std::floating_point Acc>
struct AdamWUpdate {
    Acc beta1;
    Acc beta2;
    Acc correction1;  // 1 - beta1^step
    Acc correction2;  // 1 - beta2^step
    Acc learning_rate;
    Acc epsilon;
    Acc decay_factor;  // 1 - learning_rate * weight_decay
};

// 同一批得分的损失、预测正确的样本数和得分梯度。梯度与得分同形，拥有独立存储。
template<TrainingValue T>
struct ClassificationBatch {
    accumulator_t<T> loss;
    std::size_t correct;
    Tensor<T> gradient;
};

// 按元素类型检查同步张量读写。矩阵运算等能力由使用它们的算法单独约束。
template<typename E, typename T>
concept Engine = std::is_object_v<E> && std::is_object_v<T> && std::same_as<T, std::remove_cv_t<T>> &&
    requires(const E& engine, const Shape& shape, const Tensor<T>& input, Tensor<T>& output, std::span<const T> source, std::span<T> destination) {
        { engine.valid() } noexcept -> std::same_as<bool>;
        { engine.device() } noexcept -> std::same_as<DeviceInfo>;
        { engine.template zeros<T>(shape) } -> std::same_as<EngineResult<Tensor<T>>>;
        { engine.template from_host<T>(shape, source) } -> std::same_as<EngineResult<Tensor<T>>>;
        { engine.read(input, destination) } -> std::same_as<EngineResult<void>>;
        { engine.write(output, source) } -> std::same_as<EngineResult<void>>;
    };

namespace detail {

template<typename Ids>
concept EmbeddingInput = std::same_as<Ids, Tensor<std::size_t>> || std::same_as<Ids, EmbeddingIds>;

// 跨组件复用的单项能力。只依赖计算原语的算法可以接受不提供完整读写接口的实现。
template<typename E, typename T>
concept ChecksMatrix = requires(const E& engine, const Tensor<T>& input) {
    { engine.check_matrix(input) } -> std::same_as<EngineResult<void>>;
};

template<typename E, typename T, typename Target>
concept CountsCorrect = requires(const E& engine, const Tensor<T>& x, const Tensor<Target>& y) {
    { engine.count_correct(x, y) } -> std::same_as<EngineResult<std::size_t>>;
};

template<typename E, typename T>
concept CreatesZeros = requires(const E& engine, const Shape& shape) {
    { engine.template zeros<T>(shape) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T>
concept GeneratesTensor = requires(const E& engine, const Shape& shape) {
    { engine.template generate<T>(shape, [] { return T{}; }) } -> std::same_as<EngineResult<Tensor<T>>>;
};

} // namespace detail
} // namespace neuralforge
