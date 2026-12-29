#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>

#include <neuralforge/core/device.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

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
