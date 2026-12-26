#pragma once

#include <algorithm>
#include <cstddef>
#include <expected>
#include <new>
#include <numeric>
#include <random>
#include <span>
#include <vector>

#include <neuralforge/core/precision.h>
#include <neuralforge/data/batch.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T, typename Target>
concept ShuffleEngine = ChecksMatrix<E, T> && ChecksMatrix<E, Target> &&
    requires(const E& engine, const TensorDataset<T, Target>& dataset, std::span<const std::size_t> indices) {
        dataset.gather(engine, indices);
    };

} // namespace detail

// 生成 [0, sample_count) 的随机排列。零个或一个样本不消耗随机数。
[[nodiscard]] inline EngineResult<std::vector<std::size_t>> make_shuffled_indices(std::size_t sample_count, std::mt19937_64& rng) {
    std::vector<std::size_t> indices;
    if (sample_count > indices.max_size()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    try {
        indices.resize(sample_count);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }

    std::iota(indices.begin(), indices.end(), std::size_t{0});
    if (sample_count > 1) {
        std::shuffle(indices.begin(), indices.end(), rng);
    }
    return indices;
}

// 每次调用遍历一轮，按同一组索引复制当前批次的输入和标签，保留尾批。
// 回调参数仅在本次调用期间有效。失败时立即停止，已消耗的随机数和已完成的更新不回滚。
template<typename Engine, TrainingValue T, typename Fn, TrainingTarget<T> Target = T>
requires BatchCallback<Fn, T, Target> && detail::ShuffleEngine<Engine, T, Target>
[[nodiscard]] EngineResult<void> for_each_shuffled_batch(const Engine& engine, const TensorDataset<T, Target>& dataset, std::size_t batch_size, std::mt19937_64& rng, Fn&& fn) {
    if (batch_size == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    // 在推进随机流之前验证上下文，包括空集和移动后的数据集。
    if (auto status = engine.check_matrix(dataset.inputs()); !status) {
        return status;
    }
    if (auto status = engine.check_matrix(dataset.targets()); !status) {
        return status;
    }

    const auto indices = make_shuffled_indices(dataset.size(), rng);
    if (!indices) {
        return std::unexpected(indices.error());
    }
    const std::span<const std::size_t> order{*indices};
    for (std::size_t start = 0; start < order.size();) {
        const auto count = std::min(batch_size, order.size() - start);
        const auto batch = dataset.gather(engine, order.subspan(start, count));
        if (!batch) {
            return std::unexpected(batch.error());
        }
        if (auto status = fn(batch->inputs(), batch->targets()); !status) {
            return status;
        }
        start += count;
    }
    return {};
}

} // namespace neuralforge
