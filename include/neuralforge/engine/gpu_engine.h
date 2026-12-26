#pragma once

#include <cstddef>
#include <cstring>
#include <expected>
#include <memory>
#include <span>
#include <utility>

#include <neuralforge/backend/gpu/gpu_allocation.h>
#include <neuralforge/backend/gpu/gpu_context.h>
#include <neuralforge/core/context.h>
#include <neuralforge/core/device.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/detail/transfer.h>
#include <neuralforge/engine/engine_base.h>
#include <neuralforge/engine/engine_result.h>
#include <neuralforge/engine/storage.h>
#include <neuralforge/engine/tensor.h>

namespace neuralforge {

// 同步传输、视图和 float 运算。创建独立上下文，复制引擎共享原上下文。
class GpuEngine final : public detail::EngineBase<GpuEngine, detail::GpuContext> {
    using Base = detail::EngineBase<GpuEngine, detail::GpuContext>;
    friend Base;

public:
    // 当前仅支持系统默认 Metal 设备。后端不可用时返回 backend_unavailable。
    [[nodiscard]] static EngineResult<GpuEngine> create(DeviceInfo device);

private:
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
    [[nodiscard]] static EngineResult<void> clone_impl(const Tensor<T>& input, Tensor<T>& output);

    [[nodiscard]] EngineResult<void> matmul_impl(const Tensor<float>& left, const Tensor<float>& right, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> add_column_bias_impl(const Tensor<float>& input, const Tensor<float>& bias, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> sum_columns_impl(const Tensor<float>& input, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> where_positive_impl(const Tensor<float>& condition, const Tensor<float>& values, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> scaled_difference_impl(const Tensor<float>& a, const Tensor<float>& b, float scale, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<float> squared_distance_impl(const Tensor<float>& a, const Tensor<float>& b, std::size_t divisor) const;
    [[nodiscard]] EngineResult<void> normalized_exp_columns_impl(const Tensor<float>& input, Tensor<float>& output) const;
    [[nodiscard]] EngineResult<void> normalized_exp_columns_backward_impl(const Tensor<float>& input, const Tensor<float>& dy, Tensor<float>& output) const;

    [[nodiscard]] EngineResult<void> add_inplace_impl(Tensor<float>& dst, const Tensor<float>& src) const;
    [[nodiscard]] EngineResult<void> add_scaled_inplace_impl(Tensor<float>& dst, const Tensor<float>& src, float alpha) const;

    [[nodiscard]] static context_type::BufferView buffer_view(const Tensor<float>& input) noexcept;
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
EngineResult<void> GpuEngine::clone_impl(const Tensor<T>& input, Tensor<T>& output) {
    return pack(input, writable_region(output));
}

inline GpuEngine::context_type::BufferView GpuEngine::buffer_view(const Tensor<float>& input) noexcept {
    return {*storage_of(input).gpu_handle()->buffer_, input.layout()};
}

inline EngineResult<void> GpuEngine::compute_result(context_type::ComputeResult status) noexcept {
    if (status) {
        return {};
    }
    switch (status.error()) {
    case context_type::ComputeError::size_overflow:
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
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

inline EngineResult<void> GpuEngine::scaled_difference_impl(const Tensor<float>& a, const Tensor<float>& b, float scale, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::scaled_difference_f32>(buffer_view(a), buffer_view(b), scale, dst));
}

inline EngineResult<float> GpuEngine::squared_distance_impl(const Tensor<float>& a, const Tensor<float>& b, std::size_t divisor) const {
    if (a.layout().shape().numel() > context().max_kernel_elements()) {
        return std::unexpected(EngineError{EngineErrorCode::size_overflow});
    }
    // 归约在设备上完成，命令成功后只读回一个标量。
    auto scalar = zeros<float>(Shape{});
    if (!scalar) {
        return std::unexpected(scalar.error());
    }
    auto& dst = *storage_of(*scalar).gpu_handle()->buffer_;
    auto status = compute_result(context().run<&Operations::squared_distance_f32>(buffer_view(a), buffer_view(b), divisor, dst));
    if (!status) {
        return std::unexpected(status.error());
    }
    float value{};
    if (auto result = read(*scalar, std::span{&value, 1}); !result) {
        return std::unexpected(result.error());
    }
    return value;
}

inline EngineResult<void> GpuEngine::normalized_exp_columns_impl(const Tensor<float>& input, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::softmax_f32>(buffer_view(input), dst));
}

inline EngineResult<void> GpuEngine::normalized_exp_columns_backward_impl(const Tensor<float>& input, const Tensor<float>& dy, Tensor<float>& output) const {
    auto& dst = *storage_of(output).gpu_handle()->buffer_;
    return compute_result(context().run<&Operations::softmax_backward_f32>(buffer_view(input), buffer_view(dy), dst));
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
    return with_contiguous_source(dst, src, shared, [&](const Tensor<float>& input) {
        return compute_result(context().run<&Operations::add_scaled_inplace_f32>(*target->buffer_, dst.layout(), buffer_view(input), alpha));
    });
}

} // namespace neuralforge
