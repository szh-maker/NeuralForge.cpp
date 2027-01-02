#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <expected>
#include <memory>
#include <new>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <neuralforge/core/shape.h>
#include <neuralforge/data/shuffle.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

// 每个批次独立拥有两个连续张量。第 b*T+t 个标签对应第 b 行第 t 个输入的下一个 token。
struct LanguageModelBatch {
    Tensor<std::size_t> inputs;   // [B,T]
    Tensor<std::size_t> targets;  // [1,B*T]
};

// 只在宿主端保存一份只读 token 序列。数据集副本和切分结果共享所有权，按批次选择引擎。
class LanguageModelDataset {
public:
    // 窗口长度和步长均为正，至少需要 T+1 个 token。词表范围由模型和损失函数校验。
    [[nodiscard]] static EngineResult<LanguageModelDataset> create(std::vector<std::size_t> tokens, std::size_t block_size, std::size_t stride = 1);

    // size 只计能提供完整目标的窗口。移动后的源对象没有可用窗口。
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] std::size_t token_count() const noexcept;
    [[nodiscard]] std::size_t block_size() const noexcept;
    [[nodiscard]] std::size_t stride() const noexcept;

    // 从末尾留出验证集。两段各自从首个 token 开窗，每段都必须至少有一个完整窗口。
    [[nodiscard]] EngineResult<std::pair<LanguageModelDataset, LanguageModelDataset>> split(std::size_t validation_tokens) const noexcept;

    // start 和 indices 使用窗口下标。拒绝空批和越界下标，gather 允许乱序和重复。
    template<typename Engine>
    requires detail::GeneratesTensor<Engine, std::size_t>
    [[nodiscard]] EngineResult<LanguageModelBatch> batch(const Engine& engine, std::size_t start, std::size_t count) const;

    template<typename Engine>
    requires detail::GeneratesTensor<Engine, std::size_t>
    [[nodiscard]] EngineResult<LanguageModelBatch> gather(const Engine& engine, std::span<const std::size_t> indices) const;

private:
    LanguageModelDataset(std::shared_ptr<const std::vector<std::size_t>> tokens, std::size_t block_size, std::size_t stride) noexcept;

    template<typename Engine, typename Window>
    [[nodiscard]] EngineResult<LanguageModelBatch> make_batch(const Engine& engine, std::size_t count, Window window) const;

    std::shared_ptr<const std::vector<std::size_t>> tokens_;
    std::size_t offset_ = 0;
    std::size_t count_;
    std::size_t block_size_;
    std::size_t stride_;
};

inline LanguageModelDataset::LanguageModelDataset(std::shared_ptr<const std::vector<std::size_t>> tokens, std::size_t block_size, std::size_t stride) noexcept
    : tokens_(std::move(tokens)), count_(tokens_->size()), block_size_(block_size), stride_(stride) {}

inline EngineResult<LanguageModelDataset> LanguageModelDataset::create(std::vector<std::size_t> tokens, std::size_t block_size, std::size_t stride) {
    if (block_size == 0 || stride == 0 || tokens.size() <= block_size) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    try {
        return LanguageModelDataset(std::make_shared<const std::vector<std::size_t>>(std::move(tokens)), block_size, stride);
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

inline std::size_t LanguageModelDataset::size() const noexcept {
    return tokens_ ? 1 + (count_ - block_size_ - 1) / stride_ : 0;
}

inline std::size_t LanguageModelDataset::token_count() const noexcept {
    return tokens_ ? count_ : 0;
}

inline std::size_t LanguageModelDataset::block_size() const noexcept {
    return block_size_;
}

inline std::size_t LanguageModelDataset::stride() const noexcept {
    return stride_;
}

inline auto LanguageModelDataset::split(std::size_t validation_tokens) const noexcept
    -> EngineResult<std::pair<LanguageModelDataset, LanguageModelDataset>> {
    if (validation_tokens <= block_size_ || validation_tokens >= token_count() || count_ - validation_tokens <= block_size_) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    auto train = *this;
    auto validation = *this;
    train.count_ -= validation_tokens;
    validation.offset_ += train.count_;
    validation.count_ = validation_tokens;
    return std::pair{std::move(train), std::move(validation)};
}

template<typename Engine>
requires detail::GeneratesTensor<Engine, std::size_t>
EngineResult<LanguageModelBatch> LanguageModelDataset::batch(const Engine& engine, std::size_t start, std::size_t count) const {
    const auto windows = size();
    if (count == 0 || start >= windows || count > windows - start) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return make_batch(engine, count, [start](std::size_t row) { return start + row; });
}

template<typename Engine>
requires detail::GeneratesTensor<Engine, std::size_t>
EngineResult<LanguageModelBatch> LanguageModelDataset::gather(const Engine& engine, std::span<const std::size_t> indices) const {
    const auto windows = size();
    if (indices.empty() || std::ranges::any_of(indices, [windows](std::size_t index) { return index >= windows; })) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    return make_batch(engine, indices.size(), [indices](std::size_t row) { return indices[row]; });
}

template<typename Engine, typename Window>
EngineResult<LanguageModelBatch> LanguageModelDataset::make_batch(const Engine& engine, std::size_t count, Window window) const {
    const auto input_shape = Shape::create({count, block_size_});
    if (!input_shape) {
        const auto code = input_shape.error() == ShapeError::allocation_failure
            ? EngineErrorCode::allocation_failure : EngineErrorCode::size_overflow;
        return std::unexpected(EngineError{code});
    }
    const auto target_shape = Shape::create({1, input_shape->numel()});
    if (!target_shape) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }

    // generate 按行主序调用。窗口下标已校验，只在换行时计算一次起点。
    const auto generate = [&](const Shape& shape, std::size_t shift) {
        std::size_t row = 0, remaining = 0, position = 0;
        return engine.template generate<std::size_t>(shape, [&] {
            if (remaining == 0) {
                position = offset_ + window(row++) * stride_ + shift;
                remaining = block_size_;
            }
            --remaining;
            return (*tokens_)[position++];
        });
    };
    auto inputs = generate(*input_shape, 0);
    if (!inputs) {
        return std::unexpected(inputs.error());
    }
    auto targets = generate(*target_shape, 1);
    if (!targets) {
        return std::unexpected(targets.error());
    }
    return LanguageModelBatch{std::move(*inputs), std::move(*targets)};
}

namespace detail {

template<typename Engine>
concept LanguageBatchEngine = GeneratesTensor<Engine, std::size_t> && requires(const Engine& engine) {
    { engine.valid() } -> std::same_as<bool>;
};

template<typename Fn>
concept LanguageBatchCallback = requires(Fn& fn, const Tensor<std::size_t>& inputs, const Tensor<std::size_t>& targets) {
    { fn(inputs, targets) } -> std::same_as<EngineResult<void>>;
};

template<LanguageBatchEngine Engine, LanguageBatchCallback Fn>
[[nodiscard]] EngineResult<void> visit_language_batches(
    const Engine& engine, LanguageModelDataset dataset, std::size_t batch_size,
    std::mt19937_64* rng, Fn& fn
) {
    if (batch_size == 0 || dataset.size() == 0) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    }
    if (!engine.valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    // 按值保留本轮的数据区间，回调替换外部数据集时仍与已生成的下标匹配。
    std::vector<std::size_t> order;
    if (rng) {
        auto shuffled = make_shuffled_indices(dataset.size(), *rng);
        if (!shuffled) {
            return std::unexpected(shuffled.error());
        }
        order = std::move(*shuffled);
    }
    for (std::size_t start = 0; start < dataset.size();) {
        const auto count = std::min(batch_size, dataset.size() - start);
        const auto batch = rng ? dataset.gather(engine, std::span{order}.subspan(start, count))
                               : dataset.batch(engine, start, count);
        if (!batch) {
            return std::unexpected(batch.error());
        }
        if (auto status = fn(batch->inputs, batch->targets); !status) {
            return status;
        }
        start += count;
    }
    return {};
}

} // namespace detail

// 顺序访问完整窗口，保留尾批。回调参数的引用只在本次调用内有效，复制张量可保留数据。
// 回调失败时立即停止，已完成的批次不会回滚。
template<detail::LanguageBatchEngine Engine, detail::LanguageBatchCallback Fn>
[[nodiscard]] EngineResult<void> for_each_batch(const Engine& engine, const LanguageModelDataset& dataset, std::size_t batch_size, Fn&& fn) {
    return detail::visit_language_batches(engine, dataset, batch_size, nullptr, fn);
}

// 每轮仅打乱窗口顺序，保留窗口内的时间顺序。回调失败时不回滚已消耗的随机数。
template<detail::LanguageBatchEngine Engine, detail::LanguageBatchCallback Fn>
[[nodiscard]] EngineResult<void> for_each_shuffled_batch(
    const Engine& engine, const LanguageModelDataset& dataset, std::size_t batch_size,
    std::mt19937_64& rng, Fn&& fn
) {
    return detail::visit_language_batches(engine, dataset, batch_size, &rng, fn);
}

} // namespace neuralforge
