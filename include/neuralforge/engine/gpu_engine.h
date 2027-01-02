#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <expected>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <neuralforge/backend/gpu/gpu_allocation.h>
#include <neuralforge/backend/gpu/gpu_context.h>
#include <neuralforge/core/context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/detail/transfer.h>
#include <neuralforge/engine/engine.h>
#include <neuralforge/engine/engine_base.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/storage.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

namespace detail {

// 设备端按整数标签的实际字宽读取，不能截断宽于 64 位的扩展整数。
template<typename T>
concept GpuTrainingTarget = TrainingTarget<T, float> &&
    (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);

} // namespace detail

// 同步传输、视图和 float 运算。创建独立上下文，复制引擎共享原上下文。
class GpuEngine final : public detail::EngineBase<GpuEngine, detail::GpuContext> {
    using Base = detail::EngineBase<GpuEngine, detail::GpuContext>;
    friend Base;

public:
    using BatchTotals = context_type::BatchTotals;

    // 当前仅支持系统默认 Metal 设备。后端不可用时返回 backend_unavailable。
    [[nodiscard]] static EngineResult<GpuEngine> create(DeviceInfo device);

    // 在当前线程合并同一上下文的连续命令。宿主读写、设备校验和退出回调时等待完成。
    // 不支持嵌套。失败不回滚已经发出的命令，其他线程须在调用结束后再访问相关张量。
    template<typename Fn>
    requires requires(Fn& fn) { { fn() } -> std::same_as<EngineResult<void>>; }
    [[nodiscard]] EngineResult<void> with_command_batch(Fn&& fn) const;

    // 延迟读取分类统计。返回各批平均损失按样本数加权的总和、正确数与样本数。
    // 同一线程和上下文的原地加法受设备校验保护，AdamW 更新前会先收集待校验的统计。出错前的更新不会回滚。
    template<typename Fn>
    requires requires(Fn& fn) { { fn() } -> std::same_as<EngineResult<void>>; }
    [[nodiscard]] EngineResult<BatchTotals> with_deferred_metrics(Fn&& fn) const;

    // 仅在 with_deferred_metrics 内有效。按列数归一化，梯度用于本次回调中的后续设备运算。
    // 标签和数值错误可能到同步时才报告，须检查整个回调的结果。
    template<detail::GpuTrainingTarget Target>
    [[nodiscard]] EngineResult<Tensor<float>> enqueue_log_softmax_batch(const Tensor<float>& input, const Tensor<Target>& target) const;

private:
    template<typename Fn>
    [[nodiscard]] EngineResult<void> run_commands(Fn& fn, BatchTotals* totals) const;

    using Operations = context_type::Operations;

    explicit GpuEngine(std::shared_ptr<context_type> context) noexcept;

    template<detail::GpuStorageValue T>
    [[nodiscard]] static EngineResult<Storage<T>> allocate_impl(const std::shared_ptr<context_type>& owner, std::size_t count);

    template<detail::GpuStorageValue T>
    [[nodiscard]] static EngineResult<void> zero_impl(Tensor<T>& dst);

    template<detail::GpuStorageValue T, typename Generator>
    [[nodiscard]] static EngineResult<void> generate_impl(Tensor<T>& output, Generator& generator);

    template<detail::GpuStorageValue T>
    [[nodiscard]] static EngineResult<void> read_impl(const Tensor<T>& input, std::span<T> destination);

    template<detail::GpuStorageValue T>
    [[nodiscard]] static EngineResult<void> write_impl(Tensor<T>& output, std::span<const T> values);

    template<detail::GpuStorageValue T>
    [[nodiscard]] static EngineResult<void> write_many_impl(std::span<Tensor<T>> outputs, std::span<const std::type_identity_t<T>> values);

    template<detail::GpuStorageValue T>
    [[nodiscard]] static EngineResult<void> clone_impl(const Tensor<T>& input, Tensor<T>& output);

    template<detail::GpuStorageValue T>
    [[nodiscard]] EngineResult<void> gather_columns_impl(const Tensor<T>& input, std::span<const std::size_t> indices, Tensor<T>& output) const;

    [[nodiscard]] EngineResult<void> prepare_embedding_ids_impl(const Tensor<std::size_t>& ids, detail::EmbeddingSnapshot& snapshot) const;
    [[nodiscard]] EngineResult<void> embedding_impl(const Tensor<float>& weight, const Tensor<std::size_t>& ids, bool validated, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> embedding_backward_impl(const Tensor<std::size_t>& ids, const Tensor<float>& dy, const detail::EmbeddingSnapshot* snapshot, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> matmul_impl(const Tensor<float>& left, const Tensor<float>& right, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> batched_matmul_impl(const Tensor<float>& left, const Tensor<float>& right, Tensor<float>& output, bool weighted) const;

    template<std::size_t N>
    [[nodiscard]] static EngineResult<void> check_independent_inputs(const std::array<const Tensor<float>*, N>& inputs) noexcept;

    template<std::size_t N>
    [[nodiscard]] EngineResult<void> pack_heads_impl(const std::array<const Tensor<float>*, N>& inputs, Tensor<float>& output) const;

    [[nodiscard]] EngineResult<void> matmul_bias_impl(
        const Tensor<float>& left, const Tensor<float>& right, const Tensor<float>& bias, bool positive, Tensor<float>& output
    ) const;
    [[nodiscard]] EngineResult<void> add_column_bias_impl(const Tensor<float>& input, const Tensor<float>& bias, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> sum_columns_impl(const Tensor<float>& input, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> where_positive_impl(const Tensor<float>& condition, const Tensor<float>& values, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> gelu_impl(const Tensor<float>& input, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> gelu_backward_impl(const Tensor<float>& input, const Tensor<float>& dy, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> scaled_difference_impl(const Tensor<float>& a, const Tensor<float>& b, float scale, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<float> squared_distance_impl(const Tensor<float>& a, const Tensor<float>& b, std::size_t divisor) const;
    [[nodiscard]] EngineResult<void> normalized_exp_columns_impl(const Tensor<float>& input, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> normalized_exp_columns_backward_impl(const Tensor<float>& input, const Tensor<float>& dy, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> causal_softmax_impl(const Tensor<float>& input, float scale, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> causal_softmax_backward_impl(const Tensor<float>& probabilities, const Tensor<float>& dy, float scale, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> layer_norm_impl(
        const Tensor<float>& input, const Tensor<float>& gamma, const Tensor<float>& beta,
        float epsilon, Tensor<float>& output, Tensor<float>* cache
    ) const;
    [[nodiscard]] EngineResult<void> layer_norm_backward_impl(const Tensor<float>& cache, const Tensor<float>& gamma, const Tensor<float>& dy, LayerNormGradients<float>& gradients) const;
    [[nodiscard]] EngineResult<void> layer_norm_parameter_gradients_impl(const Tensor<float>& cache, const Tensor<float>& dy, std::array<Tensor<float>, 2>& gradients) const;
    [[nodiscard]] EngineResult<void> argmax_columns_impl(const Tensor<float>& scores, Tensor<std::size_t>& output) const;

    template<detail::GpuTrainingTarget Target>
    [[nodiscard]] EngineResult<std::size_t> count_correct_impl(const Tensor<float>& scores, const Tensor<Target>& target) const;

    template<detail::GpuTrainingTarget Target>
    [[nodiscard]] EngineResult<void> confusion_matrix_impl(const Tensor<float>& scores, const Tensor<Target>& target, Tensor<std::size_t>& output) const;

    template<detail::GpuTrainingTarget Target>
    [[nodiscard]] EngineResult<float> negative_log_softmax_sum_impl(const Tensor<float>& input, const Tensor<Target>& target, std::size_t divisor) const;

    template<detail::GpuTrainingTarget Target>
    [[nodiscard]] EngineResult<void> normalized_exp_difference_impl(const Tensor<float>& input, const Tensor<Target>& target, std::size_t divisor, Tensor<float>& output) const;

    template<detail::GpuTrainingTarget Target>
    [[nodiscard]] EngineResult<void> log_softmax_batch_impl(const Tensor<float>& input, const Tensor<Target>& target, std::size_t divisor, ClassificationBatch<float>& batch) const;

    [[nodiscard]] EngineResult<void> add_inplace_impl(Tensor<float>& dst, const Tensor<float>& src) const;
    [[nodiscard]] EngineResult<void> add_scaled_inplace_impl(Tensor<float>& dst, const Tensor<float>& src, float alpha) const;
    [[nodiscard]] EngineResult<void> adamw_inplace_impl(Tensor<float>& value, const Tensor<float>& gradient, AdamWMoments<float>& moments, const AdamWUpdate<float>& update) const;
    [[nodiscard]] EngineResult<void> prepare_adamw_impl(AdamWPlan<float>& plan) const;
    [[nodiscard]] EngineResult<void> adamw_multi_inplace_impl(const AdamWPlan<float>& plan, std::span<const Tensor<float>> gradients, const AdamWUpdate<float>& update) const;
    [[nodiscard]] static context_type::AdamWCoefficients adamw_coefficients(const AdamWUpdate<float>& update) noexcept;
    [[nodiscard]] static context_type::MutableBufferView writable_view(Tensor<float>& tensor) noexcept;

    template<detail::GpuStorageValue T>
    [[nodiscard]] static context_type::BufferView buffer_view(const Tensor<T>& input) noexcept;

    template<detail::GpuTrainingTarget Target>
    [[nodiscard]] static context_type::TargetView target_view(const Tensor<Target>& target) noexcept;

    template<typename Scalar, auto Operation, typename... Args>
    [[nodiscard]] EngineResult<Scalar> reduce_f32(const Tensor<float>& input, Args... args) const;

    [[nodiscard]] static EngineResult<void> compute_result(context_type::ComputeResult status) noexcept;

    // EngineBase 已验证归属、容量和写入连续性。仅借用当前视图覆盖的字节。
    template<detail::GpuStorageValue T>
    [[nodiscard]] static std::span<std::byte> writable_region(Tensor<T>& output) noexcept;

    template<detail::GpuStorageValue T>
    [[nodiscard]] static EngineResult<void> pack(const Tensor<T>& input, std::span<std::byte> destination);
};

inline GpuEngine::GpuEngine(std::shared_ptr<context_type> context) noexcept
    : Base(std::move(context)) {}

inline EngineResult<GpuEngine> GpuEngine::create(DeviceInfo device) {
    auto context = detail::GpuContext::create(device);
    if (context) {
        return GpuEngine(std::move(*context));
    }
    switch (context.error()) {
    case ContextError::invalid_device:
        return std::unexpected(EngineError{EngineErrorCode::invalid_device});
    case ContextError::backend_unavailable:
        return std::unexpected(EngineError{EngineErrorCode::backend_unavailable});
    case ContextError::initialization_failure:
        return std::unexpected(EngineError{EngineErrorCode::initialization_failure});
    case ContextError::allocation_failure:
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
    std::unreachable();
}

template<typename Fn>
requires requires(Fn& fn) { { fn() } -> std::same_as<EngineResult<void>>; }
EngineResult<void> GpuEngine::with_command_batch(Fn&& fn) const {
    return run_commands(fn, nullptr);
}

template<typename Fn>
requires requires(Fn& fn) { { fn() } -> std::same_as<EngineResult<void>>; }
EngineResult<GpuEngine::BatchTotals> GpuEngine::with_deferred_metrics(Fn&& fn) const {
    BatchTotals totals;
    if (auto status = run_commands(fn, &totals); !status) {
        return std::unexpected(status.error());
    }
    return totals;
}

template<typename Fn>
EngineResult<void> GpuEngine::run_commands(Fn& fn, BatchTotals* totals) const {
    if (!valid()) {
        return std::unexpected(EngineError{EngineErrorCode::invalid_engine});
    }
    // 回调可以移动引擎。独立持有上下文直到最后一条命令完成。
    const auto owner = *this;
    EngineResult<void> result;
    auto work = [&] { result = fn(); };
    const auto invoke = +[](void* data) { (*static_cast<decltype(work)*>(data))(); };
    if (auto status = compute_result(owner.context().run<&Operations::with_command_batch>(&work, invoke, totals)); !status) {
        return status;
    }
    return result;
}

template<detail::GpuTrainingTarget Target>
EngineResult<Tensor<float>> GpuEngine::enqueue_log_softmax_batch(const Tensor<float>& input, const Tensor<Target>& target) const {
    if (auto status = check_class_layout(input, target); !status) {
        return std::unexpected(status.error());
    }
    return compute_matrix<float>(input.layout().shape(), [&](Tensor<float>& gradient) {
        auto& dst = *storage_of(gradient).gpu_handle()->buffer_;
        return compute_result(context().run<&Operations::enqueue_log_softmax_batch_f32>(buffer_view(input), target_view(target), dst));
    });
}

template<detail::GpuStorageValue T>
EngineResult<Storage<T>> GpuEngine::allocate_impl(const std::shared_ptr<context_type>& owner, std::size_t count) {
    return wrap_allocation<T>(detail::GpuAllocation<T>::create(owner, count));
}

template<detail::GpuStorageValue T>
std::span<std::byte> GpuEngine::writable_region(Tensor<T>& output) noexcept {
    const auto bytes = storage_of(output).gpu_handle()->writable_bytes();
    if (bytes.empty()) {
        return {};
    }
    const auto& layout = output.layout();
    const auto offset = static_cast<std::size_t>(layout.offset()) * sizeof(T);
    return bytes.subspan(offset, layout.shape().numel() * sizeof(T));
}

template<detail::GpuStorageValue T>
EngineResult<void> GpuEngine::zero_impl(Tensor<T>& dst) {
    auto bytes = writable_region(dst);
    if (bytes.empty()) {
        return std::unexpected(EngineError{EngineErrorCode::transfer_failure});
    }
    std::memset(bytes.data(), 0, bytes.size());
    return {};
}

template<detail::GpuStorageValue T, typename Generator>
EngineResult<void> GpuEngine::generate_impl(Tensor<T>& output, Generator& generator) {
    auto bytes = writable_region(output);
    if (bytes.empty()) {
        return std::unexpected(EngineError{EngineErrorCode::transfer_failure});
    }
    // 在宿主端保持生成器的调用顺序，直接写入共享缓冲区，无需临时数组。
    for (std::size_t offset = 0; offset < bytes.size(); offset += sizeof(T)) {
        const T value = static_cast<T>(generator());
        std::memcpy(bytes.data() + offset, &value, sizeof(T));
    }
    return {};
}

template<detail::GpuStorageValue T>
EngineResult<void> GpuEngine::pack(const Tensor<T>& input, std::span<std::byte> destination) {
    const auto& allocation = *storage_of(input).gpu_handle();
    const auto source = allocation.bytes();
    if (source.empty() || destination.empty()) {
        return std::unexpected(EngineError{EngineErrorCode::transfer_failure});
    }
    detail::pack_layout<T>(input.layout(), source, destination);
    return {};
}

template<detail::GpuStorageValue T>
EngineResult<void> GpuEngine::read_impl(const Tensor<T>& input, std::span<T> destination) {
    return pack(input, std::as_writable_bytes(destination));
}

template<detail::GpuStorageValue T>
EngineResult<void> GpuEngine::write_impl(Tensor<T>& output, std::span<const T> values) {
    auto bytes = writable_region(output);
    if (bytes.empty()) {
        return std::unexpected(EngineError{EngineErrorCode::transfer_failure});
    }
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return {};
}

template<detail::GpuStorageValue T>
EngineResult<void> GpuEngine::write_many_impl(std::span<Tensor<T>> outputs, std::span<const std::type_identity_t<T>> values) {
    // 映射也可能失败。先取得全部非空目标的字节区间，再一次性提交写入。
    std::vector<std::span<std::byte>> regions;
    if (outputs.size() > regions.max_size()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    try {
        regions.reserve(outputs.size());
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
    for (auto& output : outputs) {
        if (output.layout().shape().empty()) {
            continue;
        }
        const auto region = writable_region(output);
        if (region.empty()) {
            return std::unexpected(EngineError{EngineErrorCode::transfer_failure});
        }
        regions.push_back(region);
    }
    auto bytes = std::as_bytes(values);
    for (const auto region : regions) {
        std::memcpy(region.data(), bytes.data(), region.size());
        bytes = bytes.subspan(region.size());
    }
    return {};
}

template<detail::GpuStorageValue T>
EngineResult<void> GpuEngine::clone_impl(const Tensor<T>& input, Tensor<T>& output) {
    return pack(input, writable_region(output));
}

template<detail::GpuStorageValue T>
EngineResult<void> GpuEngine::gather_columns_impl(const Tensor<T>& input, std::span<const std::size_t> indices, Tensor<T>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::gather_columns>(buffer_view(input), indices, sizeof(T), dst));
}

inline EngineResult<void> GpuEngine::prepare_embedding_ids_impl(const Tensor<std::size_t>& ids, detail::EmbeddingSnapshot& snapshot) const {
    // 共享存储只在准备快照时同步。检查实际复制的字节，避免保留可写输入的别名。
    const auto bytes = writable_region(snapshot.ids);
    if (auto status = pack(ids, bytes); !status) {
        return status;
    }
    for (std::size_t offset = 0; offset < bytes.size(); offset += sizeof(std::size_t)) {
        std::size_t id;
        std::memcpy(&id, bytes.data() + offset, sizeof(id));
        if (id >= snapshot.vocab_size) {
            return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
        }
    }
    return compute_result(context().run<&Operations::prepare_embedding_groups>(bytes, snapshot.groups));
}

inline EngineResult<void> GpuEngine::embedding_impl(const Tensor<float>& weight, const Tensor<std::size_t>& ids, bool validated, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::embedding_f32>(buffer_view(weight), buffer_view(ids), validated, dst));
}

inline EngineResult<void> GpuEngine::embedding_backward_impl(const Tensor<std::size_t>& ids, const Tensor<float>& dy, const detail::EmbeddingSnapshot* snapshot, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    const auto vocab_size = output.layout().shape().dimensions()[0];
    const auto* groups = snapshot ? snapshot->groups.get() : nullptr;
    return compute_result(context().run<&Operations::embedding_backward_f32>(buffer_view(ids), buffer_view(dy), vocab_size, snapshot != nullptr, groups, dst));
}

template<detail::GpuStorageValue T>
GpuEngine::context_type::BufferView GpuEngine::buffer_view(const Tensor<T>& input) noexcept {
    return {*storage_of(input).gpu_handle()->buffer_, input.layout()};
}

template<detail::GpuTrainingTarget Target>
GpuEngine::context_type::TargetView GpuEngine::target_view(const Tensor<Target>& target) noexcept {
    return {buffer_view(target), std::integral<Target> ? sizeof(Target) : 0, std::signed_integral<Target>};
}

inline EngineResult<void> GpuEngine::compute_result(context_type::ComputeResult status) noexcept {
    if (status) {
        return {};
    }
    switch (status.error()) {
    case context_type::ComputeError::size_overflow:
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    case context_type::ComputeError::invalid_argument:
        return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
    case context_type::ComputeError::allocation_failure:
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    case context_type::ComputeError::initialization_failure:
        return std::unexpected(EngineError{EngineErrorCode::initialization_failure});
    case context_type::ComputeError::execution_failure:
        return std::unexpected(EngineError{EngineErrorCode::execution_failure});
    }
    std::unreachable();
}

inline EngineResult<void> GpuEngine::matmul_impl(const Tensor<float>& left, const Tensor<float>& right, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::matmul_f32>(buffer_view(left), buffer_view(right), dst));
}

inline EngineResult<void> GpuEngine::batched_matmul_impl(const Tensor<float>& left, const Tensor<float>& right, Tensor<float>& output, bool weighted) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::batched_matmul_f32>(buffer_view(left), buffer_view(right), weighted, dst));
}

template<std::size_t N>
EngineResult<void> GpuEngine::check_independent_inputs(const std::array<const Tensor<float>*, N>& inputs) noexcept {
    // 打包与 LayerNorm 内核需要独立绑定，空批次无需绑定。
    if (inputs.front()->layout().shape().empty()) {
        return {};
    }
    for (std::size_t i = 1; i < N; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (storage_of(*inputs[i]).shares_allocation(storage_of(*inputs[j]))) {
                return std::unexpected(EngineError{EngineErrorCode::invalid_argument});
            }
        }
    }
    return {};
}

template<std::size_t N>
EngineResult<void> GpuEngine::pack_heads_impl(const std::array<const Tensor<float>*, N>& inputs, Tensor<float>& output) const {
    const auto views = std::apply([](const auto*... input) { return std::array{buffer_view(*input)...}; }, inputs);
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::pack_heads_f32>(views, dst));
}

inline EngineResult<void> GpuEngine::matmul_bias_impl(
    const Tensor<float>& left, const Tensor<float>& right, const Tensor<float>& bias, bool positive, Tensor<float>& output
) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::matmul_bias_f32>(buffer_view(left), buffer_view(right), buffer_view(bias), positive, dst));
}

inline EngineResult<void> GpuEngine::add_column_bias_impl(const Tensor<float>& input, const Tensor<float>& bias, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::add_column_bias_f32>(buffer_view(input), buffer_view(bias), dst));
}

inline EngineResult<void> GpuEngine::sum_columns_impl(const Tensor<float>& input, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::sum_columns_f32>(buffer_view(input), dst));
}

inline EngineResult<void> GpuEngine::where_positive_impl(const Tensor<float>& condition, const Tensor<float>& values, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::where_positive_f32>(buffer_view(condition), buffer_view(values), dst));
}

inline EngineResult<void> GpuEngine::gelu_impl(const Tensor<float>& input, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::gelu_f32>(buffer_view(input), dst));
}

inline EngineResult<void> GpuEngine::gelu_backward_impl(const Tensor<float>& input, const Tensor<float>& dy, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::gelu_backward_f32>(buffer_view(input), buffer_view(dy), dst));
}

inline EngineResult<void> GpuEngine::scaled_difference_impl(const Tensor<float>& a, const Tensor<float>& b, float scale, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::scaled_difference_f32>(buffer_view(a), buffer_view(b), scale, dst));
}

template<typename Scalar, auto Operation, typename... Args>
EngineResult<Scalar> GpuEngine::reduce_f32(const Tensor<float>& input, Args... args) const {
    // 归约在设备上完成，计数直接使用整数，避免经过 float 时丢失精度。
    // 归约内核完整覆盖结果。提前从宿主清零会中断待提交的计算。
    auto scalar = allocate<Scalar>(Shape{});
    if (!scalar) {
        return std::unexpected(scalar.error());
    }
    auto& dst = *storage_of(*scalar).gpu_handle()->buffer_;
    auto status = compute_result(context().run<Operation>(buffer_view(input), args..., dst));
    if (!status) {
        return std::unexpected(status.error());
    }
    Scalar value{};
    if (auto result = read(*scalar, std::span{&value, 1}); !result) {
        return std::unexpected(result.error());
    }
    return value;
}

inline EngineResult<float> GpuEngine::squared_distance_impl(const Tensor<float>& a, const Tensor<float>& b, std::size_t divisor) const {
    return reduce_f32<float, &Operations::squared_distance_f32>(a, buffer_view(b), divisor);
}

inline EngineResult<void> GpuEngine::normalized_exp_columns_impl(const Tensor<float>& input, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::softmax_f32>(buffer_view(input), dst));
}

inline EngineResult<void> GpuEngine::normalized_exp_columns_backward_impl(const Tensor<float>& input, const Tensor<float>& dy, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::softmax_backward_f32>(buffer_view(input), buffer_view(dy), dst));
}

inline EngineResult<void> GpuEngine::causal_softmax_impl(const Tensor<float>& input, float scale, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::causal_softmax_f32>(buffer_view(input), scale, dst));
}

inline EngineResult<void> GpuEngine::causal_softmax_backward_impl(const Tensor<float>& probabilities, const Tensor<float>& dy, float scale, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::causal_softmax_backward_f32>(buffer_view(probabilities), buffer_view(dy), scale, dst));
}

inline EngineResult<void> GpuEngine::layer_norm_impl(
    const Tensor<float>& input, const Tensor<float>& gamma, const Tensor<float>& beta,
    float epsilon, Tensor<float>& output, Tensor<float>* cache
) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    auto* saved = cache ? storage_of(*cache).gpu_handle()->buffer_.get() : nullptr;
    return compute_result(context().run<&Operations::layer_norm_f32>(
        buffer_view(input), buffer_view(gamma), buffer_view(beta), epsilon, dst, saved));
}

inline EngineResult<void> GpuEngine::layer_norm_backward_impl(const Tensor<float>& cache, const Tensor<float>& gamma, const Tensor<float>& dy, LayerNormGradients<float>& gradients) const {
    auto& dx = *storage_of(gradients.dx).gpu_handle()->buffer_;
    auto status = context().run<&Operations::layer_norm_dx_f32>(buffer_view(cache), buffer_view(gamma), buffer_view(dy), dx);
    if (!status) {
        return compute_result(status);
    }
    return layer_norm_parameter_gradients_impl(cache, dy, gradients.dparams);
}

inline EngineResult<void> GpuEngine::layer_norm_parameter_gradients_impl(const Tensor<float>& cache, const Tensor<float>& dy, std::array<Tensor<float>, 2>& gradients) const {
    auto& dgamma = *storage_of(gradients[0]).gpu_handle()->buffer_;
    auto& dbeta = *storage_of(gradients[1]).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::layer_norm_params_f32>(buffer_view(cache), buffer_view(dy), dgamma, dbeta));
}

inline EngineResult<void> GpuEngine::argmax_columns_impl(const Tensor<float>& scores, Tensor<std::size_t>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::argmax_columns_f32>(buffer_view(scores), dst));
}

template<detail::GpuTrainingTarget Target>
EngineResult<std::size_t> GpuEngine::count_correct_impl(const Tensor<float>& scores, const Tensor<Target>& target) const {
    return reduce_f32<std::size_t, &Operations::count_correct_f32>(scores, target_view(target));
}

template<detail::GpuTrainingTarget Target>
EngineResult<void> GpuEngine::confusion_matrix_impl(const Tensor<float>& scores, const Tensor<Target>& target, Tensor<std::size_t>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::confusion_matrix_f32>(buffer_view(scores), target_view(target), dst));
}

template<detail::GpuTrainingTarget Target>
EngineResult<float> GpuEngine::negative_log_softmax_sum_impl(const Tensor<float>& input, const Tensor<Target>& target, std::size_t divisor) const {
    return reduce_f32<float, &Operations::negative_log_softmax_sum_f32>(input, target_view(target), divisor);
}

template<detail::GpuTrainingTarget Target>
EngineResult<void> GpuEngine::normalized_exp_difference_impl(const Tensor<float>& input, const Tensor<Target>& target, std::size_t divisor, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::normalized_exp_difference_f32>(buffer_view(input), target_view(target), divisor, dst));
}

template<detail::GpuTrainingTarget Target>
EngineResult<void> GpuEngine::log_softmax_batch_impl(const Tensor<float>& input, const Tensor<Target>& target, std::size_t divisor, ClassificationBatch<float>& batch) const {
    auto& dst = *storage_of(batch.gradient).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::log_softmax_batch_f32>(
        buffer_view(input), target_view(target), divisor, dst, batch.loss, batch.correct));
}

inline EngineResult<void> GpuEngine::add_inplace_impl(Tensor<float>& dst, const Tensor<float>& src) const {
    return add_scaled_inplace_impl(dst, src, 1.f);
}

inline EngineResult<void> GpuEngine::add_scaled_inplace_impl(Tensor<float>& dst, const Tensor<float>& src, float alpha) const {
    if (dst.layout().shape().numel() > context().max_kernel_elements()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    const auto& target = storage_of(dst).gpu_handle();
    const bool shared = target == storage_of(src).gpu_handle();
    const auto dispatch = [&](const Tensor<float>& input) {
        return compute_result(context().run<&Operations::add_scaled_inplace_f32>(*target->buffer_, dst.layout(), buffer_view(input), alpha));
    };
    if (!shared && src.layout().is_broadcast_row()) {
        return dispatch(src);
    }
    return with_contiguous_source(dst, src, shared, dispatch);
}

inline GpuEngine::context_type::MutableBufferView GpuEngine::writable_view(Tensor<float>& tensor) noexcept {
    return {*storage_of(tensor).gpu_handle()->buffer_, tensor.layout()};
}

inline GpuEngine::context_type::AdamWCoefficients GpuEngine::adamw_coefficients(const AdamWUpdate<float>& update) noexcept {
    return {
        update.beta1, update.beta2, update.correction1, std::sqrt(update.correction2),
        update.learning_rate, update.epsilon, update.decay_factor
    };
}

inline EngineResult<void> GpuEngine::adamw_inplace_impl(Tensor<float>& value, const Tensor<float>& gradient, AdamWMoments<float>& moments, const AdamWUpdate<float>& update) const {
    return compute_result(context().run<&Operations::adamw_inplace_f32>(
        writable_view(value), buffer_view(gradient), writable_view(moments.first), writable_view(moments.second), adamw_coefficients(update)));
}

inline EngineResult<void> GpuEngine::prepare_adamw_impl(AdamWPlan<float>& plan) const {
    if (!context().operations_.prepare_adamw_f32 || !context().operations_.adamw_multi_inplace_f32) {
        return {};
    }
    std::vector<context_type::AdamWBindingView> views;
    if (plan.size() > views.max_size()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    try {
        views.reserve(plan.size());
        for (std::size_t i = 0; i < plan.size(); ++i) {
            auto& binding = plan.bindings_[i];
            auto& moments = plan.moments_[i];
            const auto gradient = binding.gradient.transform([](const auto& tensor) { return buffer_view(tensor); });
            views.push_back({writable_view(binding.value), gradient,
                             writable_view(moments.first), writable_view(moments.second), binding.decay});
        }
        return compute_result(context().run<&Operations::prepare_adamw_f32>(views, plan.device_));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

inline EngineResult<void> GpuEngine::adamw_multi_inplace_impl(const AdamWPlan<float>& plan, std::span<const Tensor<float>> gradients, const AdamWUpdate<float>& update) const {
    // 只借用本次调用的梯度视图。绑定模式复用设备计划中的地址表。
    std::vector<context_type::BufferView> views;
    if (gradients.size() > views.max_size()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    try {
        views.reserve(gradients.size());
        for (const auto& gradient : gradients) {
            views.push_back(buffer_view(gradient));
        }
        return compute_result(context().run<&Operations::adamw_multi_inplace_f32>(*plan.device_, views, adamw_coefficients(update)));
    } catch (const std::bad_alloc&) {
        return std::unexpected(EngineError{EngineErrorCode::allocation_failure});
    }
}

} // namespace neuralforge
