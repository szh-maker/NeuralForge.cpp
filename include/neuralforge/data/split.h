#pragma once

#include <cstddef>
#include <expected>
#include <random>
#include <span>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/data/shuffle.h>
#include <neuralforge/data/tensor_dataset.h>
#include <neuralforge/engine/engine_result.h>

namespace neuralforge {

// 按列无放回划分，依次返回训练集和测试集。两者均为独立的连续副本。
// 要求 0 < test_count < 样本数。失败时保留源数据和调用方的随机数状态。
template<typename Engine, TrainingValue T, TrainingTarget<T> Target = T>
requires detail::ShuffleEngine<Engine, T, Target>
[[nodiscard]] auto train_test_split(const Engine& engine, const TensorDataset<T, Target>& dataset, std::size_t test_count, std::mt19937_64& rng)
    -> EngineResult<std::pair<TensorDataset<T, Target>, TensorDataset<T, Target>>> {
    if (auto status = engine.check_matrix(dataset.inputs()); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = engine.check_matrix(dataset.targets()); !status) {
        return std::unexpected(status.error());
    }
    const auto count = dataset.size();
    if (test_count == 0 || test_count >= count) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }

    // 两次 gather 均成功后再推进外部随机流，分配失败后重试可得到相同划分。
    auto next_rng = rng;
    const auto indices = make_shuffled_indices(count, next_rng);
    if (!indices) {
        return std::unexpected(indices.error());
    }
    const std::span<const std::size_t> order{*indices};
    auto train = dataset.gather(engine, order.first(count - test_count));
    if (!train) {
        return std::unexpected(train.error());
    }
    auto test = dataset.gather(engine, order.last(test_count));
    if (!test) {
        return std::unexpected(test.error());
    }
    rng = next_rng;
    return std::pair{std::move(*train), std::move(*test)};
}

} // namespace neuralforge
