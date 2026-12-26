#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <expected>

#include <neuralforge/core/precision.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept SlicesColumns = requires(const E& engine, const Tensor<T>& input, std::size_t n) {
    { engine.slice_view(input, 1, n, n) } -> std::same_as<EngineResult<Tensor<T>>>;
};

template<typename E, typename T, typename Target>
concept BatchEngine = ChecksMatrix<E, T> && ChecksMatrix<E, Target> && SlicesColumns<E, T> && SlicesColumns<E, Target>;

} // namespace detail

// 批次回调，接收输入和标签的只读视图
template<typename Fn, typename T, typename Target = T>
concept BatchCallback = TrainingTarget<Target, T> && requires(Fn& fn, const Tensor<T>& input, const Tensor<Target>& target) {
    { fn(input, target) } -> std::same_as<EngineResult<void>>;
};

// 按列顺序遍历样本。
//
// input  [input_features,  sample_count]
// target [output_features, sample_count]，类别索引可用整数张量 [1, sample_count]。
//
// batch_size 必须大于零。样本数为零时不调用回调，尾批保留剩余样本。
// 回调参数的引用仅在本次调用期间有效。按值复制 Tensor 可保留共享存储的视图，
// 需要独立副本时使用 engine.clone()。
// 回调失败时立即停止，已完成批次的操作不会回滚。
template<typename Engine, TrainingValue T, typename Fn, TrainingTarget<T> Target = T>
requires BatchCallback<Fn, T, Target> && detail::BatchEngine<Engine, T, Target>
[[nodiscard]] EngineResult<void> for_each_batch(
    const Engine& engine, const Tensor<T>& input, const Tensor<Target>& target,
    std::size_t batch_size, Fn&& fn) {
    if (batch_size == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }

    if (auto status = engine.check_matrix(input); !status) {
        return status;
    }
    if (auto status = engine.check_matrix(target); !status) {
        return status;
    }

    const auto sample_count = input.layout().shape().dimensions()[1];
    if (target.layout().shape().dimensions()[1] != sample_count) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }

    for (std::size_t start = 0; start < sample_count;) {
        const auto count = std::min(batch_size, sample_count - start);
        const auto batch_x = engine.slice_view(input, 1, start, count);
        if (!batch_x) {
            return std::unexpected(batch_x.error());
        }
        const auto batch_y = engine.slice_view(target, 1, start, count);
        if (!batch_y) {
            return std::unexpected(batch_y.error());
        }

        if (auto status = fn(*batch_x, *batch_y); !status) {
            return status;
        }

        start += count;
    }

    return {};
}

} // namespace neuralforge
