#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <expected>
#include <initializer_list>
#include <new>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/parameter.h>

namespace neuralforge::detail {

template<typename E, typename T>
concept SequenceViews = requires(const E& engine, const Tensor<T>& x, const Shape& shape) {
    { engine.check_compute_input(x, 3) } -> std::same_as<EngineResult<void>>;
    { engine.reshape_view(x, shape) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename Engine, typename T>
[[nodiscard]] EngineResult<Tensor<T>> sequence_view(const Engine& engine, const Tensor<T>& input, std::initializer_list<std::size_t> dims) {
    const auto shape = Shape::create(dims);
    if (!shape) {
        return std::unexpected(EngineError{shape.error() == ShapeError::allocation_failure
            ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow});
    }
    return engine.reshape_view(input, *shape);
}

// 先校验序列形状，再分配中间张量。涉及注意力时，归约轴 T 必须非空。
template<typename Engine, typename T>
[[nodiscard]] EngineResult<void> check_sequence_input(const Engine& engine, const Tensor<T>& input, std::size_t width, bool require_sequence) {
    if (width == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (auto status = engine.check_compute_input(input, 3); !status) {
        return std::unexpected(status.error());
    }
    const auto dims = input.layout().shape().dimensions();
    if (dims[2] != width) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }
    if (require_sequence && dims[1] == 0) {
        return std::unexpected(EngineError{EngineErrorCode::empty_reduction});
    }
    if (!input.layout().is_contiguous()) {
        return std::unexpected(EngineError{EngineErrorCode::unsupported_layout});
    }
    return {};
}

// [B,T,C] 展平为 [B*T,C]，保留存储和偏移。
template<typename Engine, typename T>
[[nodiscard]] EngineResult<Tensor<T>> token_rows(const Engine& engine, const Tensor<T>& input, std::size_t width, bool require_sequence) {
    if (auto status = check_sequence_input(engine, input, width, require_sequence); !status) {
        return std::unexpected(status.error());
    }
    const auto dims = input.layout().shape().dimensions();
    return sequence_view(engine, input, {dims[0] * dims[1], dims[2]});
}

// 只共享矩阵句柄，按传入顺序保留各自的布局，不为读取参数分配梯度。
template<TrainingValue T, ChecksMatrix<T> Engine, std::same_as<Tensor<T>>... Rest>
[[nodiscard]] EngineResult<std::array<Tensor<T>, 1 + sizeof...(Rest)>> parameter_values(const Engine& engine, const Tensor<T>& first, const Rest&... rest) {
    for (const auto* value : {&first, &rest...}) {
        if (auto status = engine.check_matrix(*value); !status) {
            return std::unexpected(status.error());
        }
    }
    try {
        return std::array{first, rest...};
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

// 两次线性投影分别校验自身的参数，这里还要排除跨投影的重叠写入。
template<TrainingValue T, BindsParameters<T> Engine>
[[nodiscard]] EngineResult<std::array<Parameter<T>, 4>> projection_parameters(const Engine& engine, const Linear<T>& input, const Linear<T>& output) {
    for (const auto* a : {&input.weight(), &input.bias()}) {
        for (const auto* b : {&output.weight(), &output.bias()}) {
            if (auto status = engine.check_disjoint(*a, *b); !status) {
                return std::unexpected(status.error());
            }
        }
    }
    auto first = input.make_parameters(engine);
    if (!first) {
        return std::unexpected(first.error());
    }
    auto last = output.make_parameters(engine);
    if (!last) {
        return std::unexpected(last.error());
    }
    return std::array{std::move((*first)[0]), std::move((*first)[1]), std::move((*last)[0]), std::move((*last)[1])};
}

} // namespace neuralforge::detail
