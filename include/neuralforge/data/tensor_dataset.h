#pragma once

#include <concepts>
#include <cstddef>
#include <expected>
#include <new>
#include <span>
#include <utility>

#include <neuralforge/core/precision.h>
#include <neuralforge/data/batch.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

namespace detail {

template<typename E, typename T>
concept GathersColumns = requires(const E& engine, const Tensor<T>& input, std::span<const std::size_t> indices) {
    { engine.gather_columns(input, indices) } -> std::same_as<EngineResult<Tensor<T>>>;
};

} // namespace detail

// 每列对应一个样本。输入 [input_features, N] 和标签 [output_features, N]
// 各自持有布局，数据集及其副本与原张量共享底层存储。类别索引可保留整数类型。
template<TrainingValue T, TrainingTarget<T> Target = T>
class TensorDataset {
public:
    using value_type = T;
    using target_type = Target;

    TensorDataset(const TensorDataset&) = default;
    TensorDataset(TensorDataset&&) noexcept = default;
    TensorDataset& operator=(TensorDataset other) noexcept;

    // 两个矩阵须属于当前引擎，列数相同，允许 N 为零。
    template<typename Engine>
    requires detail::ChecksMatrix<Engine, T> && detail::ChecksMatrix<Engine, Target>
    [[nodiscard]] static EngineResult<TensorDataset> create(const Engine& engine, const Tensor<T>& inputs, const Tensor<Target>& targets);

    // 移动后的源数据集返回零，其内部两个张量均已失效。
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] bool empty() const noexcept;

    // 借用数据集中的张量，按值复制可保留共享视图。
    [[nodiscard]] const Tensor<T>& inputs() const & noexcept;
    [[nodiscard]] const Tensor<Target>& targets() const & noexcept;
    const Tensor<T>& inputs() const && = delete;
    const Tensor<Target>& targets() const && = delete;

    // 从 start 开始取 count 列，返回共享存储的子集。越界时保留切片错误。
    template<typename Engine>
    requires detail::SlicesColumns<Engine, T> && detail::SlicesColumns<Engine, Target>
    [[nodiscard]] EngineResult<TensorDataset> subset(const Engine& engine, std::size_t start, std::size_t count) const;

    // 按当前数据集中的列索引复制样本，允许重复。输入和标签均使用独立连续存储。
    template<typename Engine>
    requires detail::GathersColumns<Engine, T> && detail::GathersColumns<Engine, Target>
    [[nodiscard]] EngineResult<TensorDataset> gather(const Engine& engine, std::span<const std::size_t> indices) const;

private:
    TensorDataset(Tensor<T> inputs, Tensor<Target> targets) noexcept;

    Tensor<T> inputs_;
    Tensor<Target> targets_;
};

template<TrainingValue T, TrainingTarget<T> Target>
TensorDataset<T, Target>::TensorDataset(Tensor<T> inputs, Tensor<Target> targets) noexcept
    : inputs_(std::move(inputs)), targets_(std::move(targets)) {}

template<TrainingValue T, TrainingTarget<T> Target>
TensorDataset<T, Target>& TensorDataset<T, Target>::operator=(TensorDataset other) noexcept {
    inputs_.swap(other.inputs_);
    targets_.swap(other.targets_);
    return *this;
}

template<TrainingValue T, TrainingTarget<T> Target>
template<typename Engine>
requires detail::ChecksMatrix<Engine, T> && detail::ChecksMatrix<Engine, Target>
EngineResult<TensorDataset<T, Target>> TensorDataset<T, Target>::create(const Engine& engine, const Tensor<T>& inputs, const Tensor<Target>& targets) {
    if (auto status = engine.check_matrix(inputs); !status) {
        return std::unexpected(status.error());
    }
    if (auto status = engine.check_matrix(targets); !status) {
        return std::unexpected(status.error());
    }
    if (inputs.layout().shape().dimensions()[1] != targets.layout().shape().dimensions()[1]) {
        return std::unexpected(EngineError{EngineErrorCode::shape_mismatch});
    }

    // 复制张量的布局可能分配内存。
    try {
        return TensorDataset(inputs, targets);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

template<TrainingValue T, TrainingTarget<T> Target>
std::size_t TensorDataset<T, Target>::size() const noexcept {
    return inputs_.valid() ? inputs_.layout().shape().dimensions()[1] : 0;
}

template<TrainingValue T, TrainingTarget<T> Target>
bool TensorDataset<T, Target>::empty() const noexcept {
    return size() == 0;
}

template<TrainingValue T, TrainingTarget<T> Target>
const Tensor<T>& TensorDataset<T, Target>::inputs() const & noexcept {
    return inputs_;
}

template<TrainingValue T, TrainingTarget<T> Target>
const Tensor<Target>& TensorDataset<T, Target>::targets() const & noexcept {
    return targets_;
}

template<TrainingValue T, TrainingTarget<T> Target>
template<typename Engine>
requires detail::SlicesColumns<Engine, T> && detail::SlicesColumns<Engine, Target>
EngineResult<TensorDataset<T, Target>> TensorDataset<T, Target>::subset(const Engine& engine, std::size_t start, std::size_t count) const {
    auto x = engine.slice_view(inputs_, 1, start, count);
    if (!x) {
        return std::unexpected(x.error());
    }
    auto y = engine.slice_view(targets_, 1, start, count);
    if (!y) {
        return std::unexpected(y.error());
    }
    return TensorDataset(std::move(*x), std::move(*y));
}

template<TrainingValue T, TrainingTarget<T> Target>
template<typename Engine>
requires detail::GathersColumns<Engine, T> && detail::GathersColumns<Engine, Target>
EngineResult<TensorDataset<T, Target>> TensorDataset<T, Target>::gather(const Engine& engine, std::span<const std::size_t> indices) const {
    auto x = engine.gather_columns(inputs_, indices);
    if (!x) {
        return std::unexpected(x.error());
    }
    auto y = engine.gather_columns(targets_, indices);
    if (!y) {
        return std::unexpected(y.error());
    }
    return TensorDataset(std::move(*x), std::move(*y));
}

// 沿用双张量接口的批次顺序、尾批处理和回调错误传播规则。
template<typename Engine, TrainingValue T, typename Fn, TrainingTarget<T> Target = T>
requires BatchCallback<Fn, T, Target> && detail::BatchEngine<Engine, T, Target>
[[nodiscard]] EngineResult<void> for_each_batch(const Engine& engine, const TensorDataset<T, Target>& dataset, std::size_t batch_size, Fn&& fn) {
    return for_each_batch(engine, dataset.inputs(), dataset.targets(), batch_size, std::forward<Fn>(fn));
}

} // namespace neuralforge
